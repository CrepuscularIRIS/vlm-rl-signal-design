"""Fresh SFT620 run. Only replace save IO, preserve stock load."""
import ctypes, gc, hashlib, inspect, json, os, time, zipfile
from pathlib import Path
import torch
import torch.distributed as dist

def receipt(destination, /, **kw):
    out=Path(os.environ["SHADOW_EVIDENCE"])/destination
    with out.open("a") as f:
        f.write(json.dumps(dict(ts=time.time(),pid=os.getpid(),**kw))+"\n")

def trim():
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)

def mem(rank, phase, path):
    c=Path('/sys/fs/cgroup')
    m=dict(x.split() for x in (c/'memory.stat').read_text().splitlines())
    receipt(f'save_rank{rank}.jsonl',phase=phase,path=str(path),current=int((c/'memory.current').read_text()),
            **{k:int(m[k]) for k in ('anon','file','inactive_file','file_dirty')})

def write_one(state, target):
    assert not os.path.exists(target)
    torch.save(state,target)
    with open(target,'rb') as f:
        os.fsync(f.fileno())
        with zipfile.ZipFile(f) as z:
            assert any(x.endswith('/data.pkl') for x in z.namelist())
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)

def sequential(self,state,path):
    # All ranks enter FSDP collectives together. Only local filesystem writes are serialized.
    failed=torch.zeros(1,dtype=torch.int32,device='cuda')
    for r in range(self.world_size):
        error=None
        if r==self.rank:
            try:
                write_one(state,path)
            except Exception as exc:
                error=exc
                failed.fill_(1)
        dist.all_reduce(failed,op=dist.ReduceOp.MAX)
        if failed.item():
            raise RuntimeError(f'checkpoint write failed at rank {r}: {path}') from error

def staged(self,path,model_path,optim_path,extra_path,options):
    from torch.distributed.checkpoint.state_dict import get_model_state_dict,get_optimizer_state_dict
    from peft import PeftModel
    assert self.world_size==4 and not isinstance(self.model._fsdp_wrapped_module,PeftModel)
    trim()
    mem(self.rank,'start',path)
    model=get_model_state_dict(self.model,options=options)
    mem(self.rank,'model',path)
    sequential(self,model,model_path)
    del model
    trim()
    dist.barrier()
    mem(self.rank,'model_released',path)
    optim=get_optimizer_state_dict(self.model,self.optimizer,options=options)
    extra={'lr_scheduler':self.lr_scheduler.state_dict(),'rng':self.get_rng_state()}
    mem(self.rank,'optim',path)
    sequential(self,optim,optim_path)
    del optim
    trim()
    write_one(extra,extra_path)
    mem(self.rank,'done',path)

def install():
    from verl.utils.checkpoint import fsdp_checkpoint_manager as mod
    manager=mod.FSDPCheckpointManager
    if getattr(manager,'_rd8b',False):return
    assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()=='525fdef04dcc8aba2973407428dc6f600f064187625a892b7d39f205db199179'
    import textwrap
    source=textwrap.dedent(inspect.getsource(manager.save_checkpoint))
    a=source.index('        model_state_dict, optim_state_dict = get_state_dict(')
    b=source.index('    # wait for everyone',a)
    source=source[:a]+'        staged(self,path,model_path,optim_path,extra_path,state_dict_options)\n\n'+source[b:]
    namespace=dict(vars(mod),staged=staged)
    exec(compile(source,'<rd8b stock HF serial save>','exec'),namespace)
    manager.save_checkpoint=namespace['save_checkpoint']
    manager._rd8b=True

def sampled(obj,outputs):
    if getattr(obj,'_rd8b_sampled',False):return
    rank=dist.get_rank()
    receipt(f'sampled_rank{rank}.jsonl',rank=rank,outputs=len(outputs),
            tokens=sum(len(c.token_ids) for x in outputs for c in x.outputs))
    obj._rd8b_sampled=True
