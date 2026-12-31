"""Frozen visual and ordered prefetch optimization, with per-step/rank audits; normal fit and checkpoint untouched."""
import os,json,time,hashlib,math
from pathlib import Path
import torch,torch.distributed as dist
import frozen_vision_cache as vc
MODE="combined"
EXACT=os.getenv("CAPTION_EXACT_OLD_MASK")=="1"
ORDERED=os.getenv("CAPTION_ORDERED_PREFETCH")=="1"
DIRECT=os.getenv("CAPTION_DIRECT_VISION_MISS")=="1"
ACTOR_EXACT=os.getenv("CAPTION_EXACT_ACTOR_MASK")=="1"
ACTOR_FP=os.getenv("CAPTION_ACTOR_FORWARD_PREFETCH")=="1"
def write(step,stage,value):
    p=Path(os.environ["CAPTION_VISION_CACHE_LOG_DIR"])/f"step{step:02d}_rank{dist.get_rank()}_{stage}.json";t=p.with_suffix(".tmp")
    t.write_text(json.dumps(value,indent=2,default=str));t.replace(p)
def probe(params):
    return [p.detach().flatten()[:128].to("cpu",copy=True) for p in params]
def memory():
    return dict(peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
def install():
    from verl.workers.actor.dp_actor import DataParallelPPOActor as A
    assert MODE in ("baseline","combined")
    vc.install()
    raw_old=A.compute_log_prob;raw_update=A.update_policy;raw_forward=A._forward_micro_batch
    if ACTOR_FP:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer
        import torch.distributed.fsdp._runtime_utils as runt
        from torch.distributed.fsdp._flat_param import HandleTrainingState
        original_pf=runt._get_handle_to_prefetch
        comm={"forward_calls":0,"forward_targets":0}
        def count_pf(state,handle):
            r=original_pf(state,handle)
            if handle is not None and runt._get_training_state(handle)==HandleTrainingState.FORWARD:
                comm["forward_calls"]+=1;comm["forward_targets"]+=int(r is not None)
            return r
        runt._get_handle_to_prefetch=count_pf
    def check(self):
        names=[(n,p) for n,p in self.actor_module.named_parameters() if ".visual." in n or n.startswith("visual.")]
        opt={id(p) for g in self.actor_optimizer.param_groups for p in g["params"]}
        assert len(names)==351 and all(not p.requires_grad and id(p) not in opt for _,p in names)
        assert self.config.disable_kl and self.config.ulysses_size==1
        self._vc_frozen_verified=True;return names
    def forward(self,micro_batch,temperature):
        if not getattr(self,"_speed_audit_forward",False):return raw_forward(self,micro_batch,temperature)
        self._speed_audit_forward=False
        # One same-input old-policy microbatch audit on each rank. Original mode first;
        # no weights, RNG, loss or data order changes. Both arms incur this audit.
        mode=MODE=="combined"
        vc.set_enabled(self,False);self._perf_exact_mask=False
        with torch.no_grad():ref=raw_forward(self,micro_batch,temperature).detach()
        self._perf_exact_mask=EXACT;self._vc_direct_miss=DIRECT
        vc.set_enabled(self,mode,1 if mode else 0)
        out=raw_forward(self,micro_batch,temperature)
        valid=micro_batch["response_mask"].bool() if EXACT else torch.ones_like(out,dtype=torch.bool)
        dif=(ref[valid].float()-out[valid].float()).abs()
        self._speed_lp_audit=dict(shape=list(out.shape),active_tokens=int(valid.sum()),max_abs=float(dif.max()) if dif.numel() else 0.,mean_abs=float(dif.mean()) if dif.numel() else 0.,finite=bool(torch.isfinite(out[valid]).all()),bitwise=bool(torch.equal(ref[valid],out[valid])))
        return out
    def old(self,data,*args,**kwargs):
        step=getattr(self,"_speed_step",int(os.environ.get("SC_RESUMED_STEP","0")))+1;self._speed_step=step
        check(self);vc.reset();self._perf_ordered_prefetch=ORDERED;self._perf_exact_mask=EXACT;self._vc_direct_miss=DIRECT;vc.set_enabled(self,MODE=="combined",0)
        self._speed_audit_forward=True
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
        try:lp=raw_old(self,data,*args,**kwargs)
        finally:self._speed_audit_forward=False;self._perf_exact_mask=False;vc.set_enabled(self,False)
        torch.cuda.synchronize();elapsed=time.perf_counter()-t
        valid=lp[data.batch["response_mask"].bool()]
        assert torch.isfinite(valid).all()
        rec=dict(seconds=elapsed,cache=vc.receipt(),prefetch=getattr(self,"_perf_prefetch_stats",{}),audit=self._speed_lp_audit,valid_tokens=valid.numel(),valid_lp_sha256=hashlib.sha256(valid.detach().float().cpu().numpy().tobytes()).hexdigest(),**memory())
        write(step,"old",rec)
        assert rec["audit"]["finite"] and rec["audit"]["max_abs"]<=1e-5,rec["audit"]
        assert all(all(x["bitwise"]) for x in vc.verified)
        return lp
    def update(self,data,*args,**kwargs):
        step=self._speed_step
        frozen=check(self);before=[p.detach().to("cpu",copy=True) for _,p in frozen]
        params=[p for p in self.actor_module.parameters() if p.requires_grad]
        p0=probe(params);lr=[float(g["lr"]) for g in self.actor_optimizer.param_groups]
        self._perf_ordered_prefetch=ORDERED;self._perf_exact_mask=ACTOR_EXACT;self._vc_direct_miss=DIRECT
        prefetch_states=[]
        if ACTOR_FP:
            wrappers=[m for m in self.actor_module.modules() if isinstance(m,FSDP) and isinstance(m._fsdp_wrapped_module,Qwen3VLTextDecoderLayer)]
            assert len(wrappers)==36 and isinstance(self.actor_module,FSDP), "Actor forward-prefetch preset requires validated Qwen3-VL-4B FSDP layout"
            prefetch_states=[(m,m.forward_prefetch) for m in [self.actor_module,*wrappers]]
            comm.update(forward_calls=0,forward_targets=0)
        try:
            for layer,_ in prefetch_states:layer.forward_prefetch=True
            vc.set_enabled(self,MODE=="combined",1 if MODE=="combined" else 0)
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
            m=raw_update(self,data,*args,**kwargs)
        finally:
            vc.set_enabled(self,False);self._perf_exact_mask=False
            for layer,previous in prefetch_states:layer.forward_prefetch=previous
        torch.cuda.synchronize();elapsed=time.perf_counter()-t;mem=memory()
        changed=[n for (n,p),v in zip(frozen,before,strict=True) if not torch.equal(p.detach().cpu(),v)]
        p1=probe(params);deltas=[float((a.float()-b.float()).abs().max()) for a,b in zip(p0,p1,strict=True) if a.numel()]
        grad=[float(x) for x in m["actor/grad_norm"]]
        receipt=dict(seconds=elapsed,cache=vc.receipt(),prefetch=getattr(self,"_perf_prefetch_stats",{}),actor_exact_mask=ACTOR_EXACT,actor_forward_prefetch=ACTOR_FP,comm=dict(comm) if ACTOR_FP else {},actor_mb=self.config.micro_batch_size_per_device_for_update,lr=lr,grad_norm=grad,optimizer_steps=len(grad),visual_weights_changed=changed,trainable_probe_changed=sum(x>0 for x in deltas),trainable_probe_max_delta=max(deltas,default=0),**mem)
        write(step,"actor",receipt)
        assert not changed and all(all(x["bitwise"]) for x in vc.verified)
        assert grad and all(math.isfinite(x) for x in grad)
        vc.reset();return m
    A._forward_micro_batch=forward;A.compute_log_prob=old;A.update_policy=update
