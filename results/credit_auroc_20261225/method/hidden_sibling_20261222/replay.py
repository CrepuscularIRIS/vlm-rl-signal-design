import json,time,os,sys,hashlib
from pathlib import Path
import torch,numpy as np
from torch.nn import functional as F
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from caption_contracts import positions_for_sequence,validate_images
import caption_env as env
from verl.utils.dataset import process_image
rank=int(sys.argv[1]);model=os.environ['model']
proc=AutoProcessor.from_pretrained(model,local_files_only=True)
tok=proc.tokenizer
def kernel(x):
    z=F.normalize(x.double(),dim=-1)
    return z@z.T
def old():
    data={}
    for i in range(4):
        a=np.load(f'../sg_update_probe_20261218/result{i}.npz');offset=0
        arr=a['data']
        for m in json.loads(a['meta'].item()):
            v=[]
            for field,t,word,n,border in m['fields']:
                if t==1 and field in ['caption','box']:v.extend(arr[offset:offset+n,0].tolist())
                offset+=n
            if v:data[m['step'],m['uid'],m['i']]=v
        assert offset==len(arr)
    return data
def encode(g):
    e=env.CropEnv(g['path'])
    msg=[dict(role='system',content=env.proto.SYSTEM),dict(role='user',content=[dict(type='text',text=g['head']+'\n'),dict(type='image'),dict(type='text',text=g['tail'])])]
    text=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
    im=process_image(e.images[0],65536,2000000)
    root=proc(images=[im],text=[text],add_special_tokens=False,return_tensors='pt').input_ids[0].tolist()
    ims=[];ids=[];N=len(root);offsets=[]
    for i,r in enumerate(g['rows']):
        # first crop always points to original
        parsed=env.proto.parse_step(tok.decode(r['req'],skip_special_tokens=True).strip())
        assert e.step(parsed) and list(e.boxes[-1])==g['box'][i]
        ims.extend([im,process_image(e.images[-1],65536,2000000)])
        ids.append(root+r['req']+r['rec'])
        e.images=e.images[:1];e.boxes=e.boxes[:1];e.available=e.available[:1];e.crops=0
    grid=proc.image_processor(images=ims,return_tensors='pt')
    shape=grid.image_grid_thw.tolist()
    L=max(map(len,ids));assert L<32768
    padded=torch.full((8,L),tok.pad_token_id,dtype=torch.long)
    mask=torch.zeros_like(padded)
    xyz=torch.zeros((3,8,L),dtype=torch.long)
    selected=[];captions=[];visual=[];ends=[];labels=[]
    for i,(x,r) in enumerate(zip(ids,g['rows'])):
        q=shape[i*2:i*2+2]
        spans=validate_images(x,q,proc);assert len(spans)==2
        pad=L-len(x);base=pad+N
        padded[i,pad:]=torch.tensor(x);mask[i,pad:]=1
        xyz[:,i,pad:]=positions_for_sequence(proc,x,q,3)
        visual.append(tuple(pad+k for k in spans[1]))
        ends.append([base-1,base+max(r['c']),base+len(r['req'])-1,L-1])
        for f in ('c','b'):
            idx=r[f];assert all(0<=k<len(r['req']) for k in idx)
            selected.extend((i,base+k) for k in idx)
            labels.extend([i*2+int(f=='b')]*len(idx))
    return dict(input_ids=padded.cuda(),position_ids=xyz.cuda(),attention_mask=mask.cuda(),use_cache=False,**grid.to('cuda'),return_dict=True),visual,ends,selected,labels
def timer():
    torch.cuda.synchronize()
    return time.monotonic()
@torch.inference_mode()
def run():
    tic=timer()
    net=Qwen3VLForConditionalGeneration.from_pretrained(model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='flash_attention_2').requires_grad_(False).eval().cuda()
    ref=old()
    print('loaded',timer()-tic,flush=True)
    ids0=torch.arange(8,device='cuda')
    with open(f'out{rank}.jsonl','w') as out:
        for j,g in enumerate(map(json.loads,open(f'panel{rank}.jsonl'))):
            t0=timer();kw,visual,ends,ps,fields=encode(g);t1=timer()
            h=net.model(**kw).last_hidden_state
            t2=timer()
            ends=torch.tensor(ends,device='cuda')
            root,cap,req,obs=[h[ids0,k].float() for k in ends.T]
            rooterror=(root-root[0]).abs().max().item()
            if j==0:print('root_error',rooterror,visual[0],h.shape,flush=True)
            image=torch.stack([h[i,a:b].float().mean(0) for i,(a,b) in enumerate(visual)])
            assert all(a>int(ends[i,2]) and b<=int(ends[i,3]) for i,(a,b) in enumerate(visual))
            i,k=torch.tensor(ps,device='cuda').T
            y=kw['input_ids'][i,k]
            z=h[i,k-1];m=F.one_hot(torch.tensor(fields,device='cuda'),16).T.float()
            C=m[0::2];B=m[1::2];R=C+B
            result=dict(caption=kernel(cap),request=kernel(req),observe=kernel(obs),image=kernel(image))
            t3=timer()
            logits=net.lm_head(z).float()
            logits[:,151655]-=100.
            logp=logits.log_softmax(1)
            lp=logp.gather(1,y[:,None]).flatten()
            del logits
            err=-logp.exp_();del logp
            err.scatter_add_(1,y[:,None],torch.ones((len(y),1),device=y.device))
            t4=timer()
            word=torch.zeros((8,err.size(1)),device=y.device)
            word.scatter_add_(1,y[None,:].expand(8,-1),R)
            result['words']=kernel(word)
            for name,weights in zip(['res_caption','res_box','res_request'],[C,B,R]):
                result[name]=kernel(weights@err)
            t5=timer()
            K=(err@err.T)*(z.float()@z.float().T)
            ker=R@K@R.T
            denom=ker.diagonal().clamp(min=1e-20).sqrt()
            result['head']=ker/(denom[:,None]*denom[None,:])
            t6=timer()
            table=torch.stack(list(result.values()))
            assert torch.isfinite(table).all() and (table.diagonal(dim1=1,dim2=2)>.99).all()
            vals=table.cpu().numpy()
            lengths=R.sum(1)
            checks=[]
            if j==0:
                print('score',lp[:4],flush=True)
            for n in range(8):
                key=(g['step'],g['q'],n)
                if key in ref:
                    u=lp[i==n].cpu().numpy();v=np.array(ref[key])
                    assert u.shape==v.shape
                    checks.append([n,len(u),float(abs(u-v).mean()),float(abs(u-v).max())])
            row=dict(index=g['index'],q=g['q'],step=g['step'],root_error=rooterror,length=lengths.tolist(),avg_lp=((R@lp)/lengths).tolist(),checks=checks,sec=np.diff([t0,t1,t2,t3,t4,t5,t6]).tolist(),kernels={name:vals[f].tolist() for f,name in enumerate(result)})
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
            del err,h,kw,word,z
            if j%12==0:print('at',j,g['step'],timer()-tic,flush=True)
    print('DONE',j+1,timer()-tic,torch.cuda.max_memory_allocated(),flush=True)
run()
