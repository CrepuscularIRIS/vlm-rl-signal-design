import torch,os,time,json
import torch.distributed as dist
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group(backend='nccl')
assert dist.get_world_size()==4
x=torch.rand((512,2560),device='cuda')
y=torch.empty((2048,2560),device='cuda')
sign=torch.tensor([1,-1]*4,device='cuda',dtype=x.dtype).reshape(1,8,1)
def trial(collect):
    if collect:dist.all_gather_into_tensor(y,x)
    else:
        z=y.view(256,8,2560)
        k=z@z.transpose(1,2)
        r=k@sign
        assert r.shape==(256,8,1)
    torch.cuda.synchronize()
for typ in [True,False]:
    for _ in range(8):trial(typ)
    dist.barrier()
    times=[]
    for _ in range(50):
        t=time.perf_counter();trial(typ);times.append(time.perf_counter()-t)
    print(json.dumps(dict(rank=rank,collect=typ,times=times)),flush=True)
dist.destroy_process_group()
