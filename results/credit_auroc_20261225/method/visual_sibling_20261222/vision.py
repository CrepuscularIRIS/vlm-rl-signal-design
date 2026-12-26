import time,json,os,hashlib,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
from safetensors import safe_open
from caption_env import render_view,render_views
from PIL import ImageStat
rank=int(sys.argv[1])
torch.cuda.set_device(rank)
model=os.environ['model']
data=list(map(json.loads,open('panel.jsonl')))[rank::4]
proc=AutoProcessor.from_pretrained(model,local_files_only=True)
cfg=AutoConfig.from_pretrained(model).vision_config
cfg.torch_dtype=torch.bfloat16
cfg._attn_implementation='flash_attention_2'
with safe_open(model+'/model.safetensors',framework='pt',device='cpu') as sf:
 sd={k[len('model.visual.'):]:sf.get_tensor(k) for k in sf.keys() if k.startswith('model.visual.')}
assert len(sd)==315
net=Qwen3VLVisionModel(cfg).eval().requires_grad_(False)
net.load_state_dict(sd,strict=True,assign=True)
del sd
net=net.cuda().bfloat16()
def prepare(g):
    assert hashlib.sha256(Path(g['path']).read_bytes()).hexdigest()==g['fam']
    b=[box for box,y in zip(g['box'],g['y']) if y>=0]
    imgs=[render_view(g['path'],tuple(x),65536,2000000) for x in b]
    rgb=np.array([ImageStat.Stat(v).mean for v in imgs])
    grid=proc.image_processor(images=imgs,return_tensors='pt')
    lens=(grid.image_grid_thw.prod(1)//4).tolist()
    assert all(n==im.width*im.height//1024 for n,im in zip(lens,imgs))
    return imgs,rgb,grid,lens
def sync():torch.cuda.synchronize()
def pool(x,lens):
    return F.normalize(torch.stack([p.mean(0,dtype=torch.float32) for p in x.split(lens)]),dim=1)
def now():sync();return time.perf_counter()
@torch.inference_mode()
def run():
    rows=[];meta=[];timings=[];t0=now()
    for j,g in enumerate(data):
        imgs,rgb,grid,lens=prepare(g)
        if j==0:
            views=render_views(g['path'],[b for b,y in zip(g['box'],g['y']) if y>=0],65536,2000000)
            assert all(a.tobytes()==b.tobytes() for a,b in zip(imgs,views[1:]))
        x=grid.pixel_values.cuda().bfloat16();sz=grid.image_grid_thw.cuda()
        t=now()
        main,deep=net(x,sz)
        t1=now()
        assert len(deep)==3 and main.shape==(sum(lens),2560)
        z=pool(main,lens);host=z.cpu()
        t2=now()
        late=pool(deep[-1],lens).cpu()
        assert torch.isfinite(host).all() and torch.isfinite(late).all()
        arr=np.zeros((8,5123),dtype='float32')
        arr[np.array(g['y'])>=0]=np.column_stack((host.numpy(),late.numpy(),rgb))
        rows.append(arr)
        if j==0:
            main2,ds=net(x,sz)
            assert torch.equal(main2,main) and torch.equal(pool(main2,lens),z)
            print('verified',main.shape,net.config._attn_implementation,flush=True)
            del main2,ds
        if 1<=j<=24:
            for _ in range(2):pool(main,lens).cpu()
            start=now()
            for _ in range(30):pool(main,lens).cpu()
            cold=(now()-start)/30
            start=now()
            for _ in range(30):pool(main,lens)
            hot=(now()-start)/30
            a=host.cuda()
            start=now()
            for _ in range(30):a.cpu()
            cp=(now()-start)/30
            timings.append(dict(pool_cpu=cold,pool_gpu=hot,copy=cp,n=len(lens),tokens=sum(lens)))
        meta.append(dict(index=g['index'],tokens=lens,vis=t1-t,pool_cpu=t2-t1))
        del main,deep,x,sz
        if j%25==0:print('done',j,now()-t0,flush=True)
    np.save(f'features{rank}.npy',np.stack(rows))
    info=dict(rank=rank,task_s=now()-t0,peak=torch.cuda.max_memory_allocated(),stats=meta,micro=timings)
    Path(f'meta{rank}.json').write_text(json.dumps(info))
    print('complete',len(rows),info['task_s'],info['peak'],flush=True)
run()
