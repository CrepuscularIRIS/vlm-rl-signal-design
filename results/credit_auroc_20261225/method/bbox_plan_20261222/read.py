import os,json,sys,time
from pathlib import Path
from build import variants
old=Path(__file__).resolve().parents[1]/'choice_kernel_20261222'
sys.path.insert(0,str(old))
from replay import prepare,clock,home,Qwen3VLForConditionalGeneration,AutoProcessor
from kernels import gram,cosine
from patch import patch_to_linear
import torch
import torch.nn.functional as F

def kernel(z):
    v=F.normalize(z.double(),dim=-1)
    return v@v.T

def group(net,proc,g,src,verify):
    tic=clock()
    kw,_,_,_=prepare(g,src,proc)
    xs=list(variants(g['rows']))
    x=torch.nn.utils.rnn.pad_sequence([torch.tensor(a) for a,b,c in xs],batch_first=True,
            padding_value=proc.tokenizer.pad_token_id).cuda()
    pos=(torch.arange(x.shape[1],device='cuda')+kw['position_ids'].max()+1)[None,None].expand(3,len(xs),-1)
    ids=torch.arange(len(xs),device='cuda')
    st=torch.tensor([s for a,b,s in xs],device='cuda')
    end=torch.tensor([b[-1] for a,b,s in xs],device='cuda')
    t1=clock()
    kv=net.model(**kw,attention_mask=torch.ones_like(kw['input_ids']),use_cache=True).past_key_values
    kv.batch_repeat_interleave(len(xs))
    h=net.model.language_model(input_ids=x,position_ids=pos,past_key_values=kv,use_cache=True,return_dict=True).last_hidden_state
    del kv
    t2=clock()
    first=h[ids,st[:,0]-1]
    same=[(z.float()-z[0].float()).abs().max().item() for z in first[8:].split(8)]
    assert max(same)==0,same
    choices={}
    cap=h[ids[:8],torch.tensor([max(r['c']) for r in g['rows']],device='cuda')]
    vals={'cap':kernel(cap)}
    for name,z in [('pre',first),('zero',h[ids,st[:,0]]),('post',h[ids,end]),
            ('y1',h[ids,st[:,1]-1]),('x2',h[ids,st[:,2]-1]),('y2',h[ids,st[:,3]-1])]:
        for j,v in enumerate(z.split(8)):vals[str(j)+name]=kernel(v)
    for j in range(4):
        i,k=torch.tensor([(r,k) for r in range(8) for k in xs[8*j+r][1]],device='cuda').T
        z=h[i+8*j,k-1]
        y=x[i+8*j,k]
        m=F.one_hot(i,8).T.float()
        logits=net.lm_head(z).float()
        logits[:,151655]-=100
        lp=logits.log_softmax(-1)
        chosen=lp.gather(1,y[:,None]).flatten()
        del logits
        choices[str(j)]=((m@chosen)/m.sum(1)).tolist()
        raw=gram(z.float(),lp.exp_(),y,m[None].expand(3,-1,-1))[0]
        del lp
        for name,v in zip('HXUTPG',cosine(raw[:6])):vals[str(j)+name]=v
    mat=torch.stack(list(vals.values()))
    assert torch.isfinite(mat).all() and (mat.diagonal(dim1=1,dim2=2)>.99999).all()
    t3=clock()
    check=None
    if verify:
        a=(g['index']%4)*8+(g['index']%7)
        n=len(xs[a][0]);L=kw['input_ids'].size(1)
        kw['input_ids']=torch.cat([kw['input_ids'],x[a:a+1,:n]],-1)
        kw['position_ids']=torch.cat([kw['position_ids'],pos[:,a:a+1,:n]],-1)
        dh=net.model(**kw,attention_mask=torch.ones_like(kw['input_ids']),use_cache=False).last_hidden_state[0,L:]
        ix=torch.tensor(xs[a][1],device='cuda')
        cs=F.cosine_similarity(dh[ix-1].float(),h[a,ix-1].float())
        def lp0(v):
            l=net.lm_head(v[ix-1]).float();l[:,151655]-=100
            return l.log_softmax(-1).gather(1,x[a,ix,None])
        diff=(lp0(dh)-lp0(h[a])).abs()
        check=dict(row=a,n=len(ix),cos_min=cs.min().item(),cos_mean=cs.mean().item(),mae=diff.mean().item(),max=diff.max().item())
        assert check['cos_mean']>.99 and check['mae']<.1,check
    return dict(index=g['index'],q=g['q'],step=g['step'],K=dict(zip(vals,mat.tolist())),same=same,lp=choices,check=check,sec=[t1-tic,t2-t1,t3-t2])

@torch.inference_mode()
def main(rank):
    groups=sorted([g for f in (home/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open())],key=lambda r:(r['step'],r['q']))
    assert len(groups)==len(set(r['index'] for r in groups))==787
    proc=AutoProcessor.from_pretrained(os.environ['MODEL'],local_files_only=True)
    paths=json.loads((home/'sources.json').read_text())
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.enable_cudnn_sdp(False)
    start=clock()
    net=Qwen3VLForConditionalGeneration.from_pretrained(os.environ['MODEL'],local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa').requires_grad_(False).eval().cuda()
    patch_to_linear(net)
    file=Path(f'receipts/data{rank}.jsonl')
    done=[r['index'] for r in map(json.loads,file.open())] if file.exists() else []
    part=groups[rank::2]
    assert done==[g['index'] for g in part[:len(done)]]
    with file.open('a') as out:
        for j,g in enumerate(part):
            if j<len(done):continue
            row=group(net,proc,g,paths[g['fam']],j%50==0)
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
            if j%25==0:print(j,clock()-start,row['check'],torch.cuda.max_memory_allocated())
    print('DONE',len(part),clock()-start,torch.cuda.max_memory_allocated())
if __name__=='__main__':main(int(sys.argv[1]))
