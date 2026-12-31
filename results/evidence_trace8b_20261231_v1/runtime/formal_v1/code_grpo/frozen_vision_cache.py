"""Frozen Qwen3-VL visual cache; isolated validation only.

Each image is keyed by the immutable source view recipe, grid and dtype.
FSDP visual blocks may participate in collectives, so a rank only skips
vision if ALL ranks hit; otherwise every rank executes the visual blocks
once (a real dummy image on locally all-hit ranks). Outputs include all
DeepStack levels. Host cache is bounded per rank and scoped to one test
Runner step; no rollout/actor backend sharing.
"""
from collections import OrderedDict,Counter
from pathlib import Path
import os,threading,time,math
import torch
import torch.distributed as dist
_tls=threading.local()
cache=OrderedDict()
cache_bytes=0
stats=Counter()
verified=[]
path_stat={}
def reset():
    global cache_bytes
    cache.clear();cache_bytes=0;stats.clear();verified.clear();path_stat.clear()
def receipt():
    return dict(stats=dict(stats),bytes=cache_bytes,verified=list(verified))
def set_enabled(actor,flag,verify=0):
    actor._vc_enabled=bool(flag)
    actor._vc_mode="cache" if flag is True else flag
    actor._vc_verify=verify
def _get_keys(micro_batch):
    mm=micro_batch.get("multi_modal_inputs")
    if mm is None or len(mm)==0:raise RuntimeError("No multimodal recipes")
    keys=[];expected=[]
    for m in mm:
        rec=m["_recipe"];r=rec["caption_recipe"];p=r["path"]
        if p not in path_stat:
            st=os.stat(p);path_stat[p]=(st.st_size,st.st_mtime_ns)
        boxes=[None]+list(r["boxes"])
        if r.get("overview_first"):
            boxes[1]=[*boxes[1],-1]
        grid=rec["caption_grid"]
        assert len(boxes)==len(grid),(len(boxes),len(grid))
        for b,g in zip(boxes,grid,strict=True):
            keys.append((p,path_stat[p],None if b is None else tuple(int(v) for v in b),
                         r["min_px"],r["max_px"],tuple(g)))
            expected.append(tuple(g))
    return keys,expected
def install():
    from verl.workers.actor.dp_actor import DataParallelPPOActor as A
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel as V
    if getattr(V,"_frozen_cache_installed",False):return
    native=V.forward
    raw_actor=A._forward_micro_batch
    def actor_forward(self,micro_batch,temperature):
        if not getattr(self,"_vc_enabled",False):
            return raw_actor(self,micro_batch,temperature)
        assert getattr(_tls,"ctx",None) is None
        keys,grids=_get_keys(micro_batch)
        _tls.ctx=(self,keys,grids)
        try:return raw_actor(self,micro_batch,temperature)
        finally:_tls.ctx=None
    @torch.no_grad()
    def cached(self,hidden_states,grid_thw,**kwargs):
        global cache_bytes
        ctx=getattr(_tls,"ctx",None)
        if ctx is None:return native(self,hidden_states,grid_thw,**kwargs)
        actor,raw_keys,expected=ctx
        assert getattr(actor,"_vc_frozen_verified",False),"Verify original frozen optimizer membership outside FSDP forward"
        if not stats["transient_checked"]:
            names=[n for n,p in self.named_parameters() if p.requires_grad]
            stats["transient_checked"]=1
            stats["transient_trainable_views"]=len(names)
            print("[vision-cache] transient FSDP visual views requiring grad",names[:12],flush=True)
        assert all(getattr(m,"attention_dropout",0)==0 for m in self.modules())
        assert all(not isinstance(m,torch.nn.Dropout) or m.p==0 for m in self.modules())
        if actor._vc_mode=="nograd":
            stats["nograd_calls"]+=1
            return native(self,hidden_states,grid_thw,**kwargs)
        # Qwen3-VL image grid order must agree with the collated recipes.
        g=[tuple(x) for x in grid_thw.detach().cpu().tolist()]
        assert g==expected and len(raw_keys)==len(g)
        keys=[(id(self),str(hidden_states.dtype),*k) for k in raw_keys]
        rows=[math.prod(x) for x in g];merge=self.spatial_merge_size**2
        assert sum(rows)==hidden_states.shape[0] and all(x%merge==0 for x in rows)
        bounds=[0]
        for r in rows:bounds.append(bounds[-1]+r)
        stats["calls"]+=1;stats["views"]+=len(keys)
        found={};missing=[];seen=set();gpu_misses={}
        for i,k in enumerate(keys):
            if k in cache:
                found[k]=cache[k];cache.move_to_end(k);stats["hit_views"]+=1
            elif k in seen:
                stats["within_batch_duplicates"]+=1
            else:
                missing.append(i);seen.add(k)
        # Match FSDP visual layer calls across ranks. Cache only for the all-image
        # caption adapter, and leave the language transformer path unchanged.
        need=torch.tensor(int(bool(missing)),device=hidden_states.device,dtype=torch.int32)
        if dist.is_initialized():dist.all_reduce(need,op=dist.ReduceOp.MAX)
        if need.item():
            subset=missing or [0]; stats["global_visual_calls"]+=1
            if not missing:stats["dummy_visual_calls"]+=1
            x=torch.cat([hidden_states[bounds[i]:bounds[i+1]] for i in subset],0)
            gg=grid_thw[subset]
            main,deep=native(self,x,gg,**kwargs)
            assert len(deep)==3
            if missing:
                stats["encoded_views"]+=len(missing)
                lengths=[rows[i]//merge for i in missing]
                split=[z.split(lengths,dim=0) for z in (main,*deep)]
                budget=int(float(os.getenv("CAPTION_VISION_CACHE_GB","4"))*2**30)
                for j,i in enumerate(missing):
                    k=keys[i];parts=tuple(z[j].detach().to("cpu",copy=True).contiguous() for z in split)
                    size=sum(z.numel()*z.element_size() for z in parts);found[k]=parts
                    if getattr(actor,"_vc_direct_miss",False):
                        gpu_misses[k]=tuple(z[j] for z in split)
                        stats["direct_miss_views"]+=1
                    if size<=budget:
                        cache[k]=parts;cache_bytes+=size
                        while cache_bytes>budget:
                            _,v=cache.popitem(last=False);cache_bytes-=sum(z.numel()*z.element_size() for z in v)
            del x,gg,main,deep
        else:stats["all_rank_hit_calls"]+=1
        assert all(k in found for k in keys)
        # Per-forward GPU copies deduplicate repeated keys as well.
        gpu_parts={k:(gpu_misses[k] if k in gpu_misses else tuple(z.to(device=hidden_states.device) for z in found[k])) for k in set(keys)}
        result=[torch.cat([gpu_parts[k][j] for k in keys],0) for j in range(4)]
        assert result[0].shape[0]==sum(rows)//merge
        if actor._vc_verify>0:
            actor._vc_verify-=1
            main,deep=native(self,hidden_states,grid_thw,**kwargs)
            ref=[main,*deep]
            diffs=[float((a.float()-b.float()).abs().max()) for a,b in zip(ref,result,strict=True)]
            verified.append(dict(mode="train" if self.training else "eval",views=len(keys),
                                 max_abs=diffs,bitwise=[torch.equal(a,b) for a,b in zip(ref,result,strict=True)]))
            del ref,main,deep
        return result[0],result[1:]
    # Do not decorate the native fallback with no_grad when the cache is disabled:
    # production visual tower may be trainable in separate experiments.
    def forward(self,hidden_states,grid_thw,**kwargs):
        if getattr(_tls,"ctx",None) is None:return native(self,hidden_states,grid_thw,**kwargs)
        return cached(self,hidden_states,grid_thw,**kwargs)
    A._forward_micro_batch=actor_forward
    V.forward=forward;V._frozen_cache_installed=True
