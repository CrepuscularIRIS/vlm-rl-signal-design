"""Frozen SG8, first request only. No sampling, labels or optimization."""
import ast, json, os, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from kernels import gram, cosine

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'obs/src/formal_v1'))
import present as fv
home=Path(os.environ['home'])
source=(ROOT/'external/repos/EasyR1/verl/models/transformers/qwen3_vl.py').read_text()
node=next(a for a in ast.parse(source).body if getattr(a,'name','')=='get_rope_index')
ns={'torch':torch}
exec('from __future__ import annotations\n'+ast.get_source_segment(source,node),ns)
rope=ns['get_rope_index']

def prepare(g,src,proc):
    msg=[dict(role='system',content=fv.proto.SYSTEM),dict(role='user',content=[
        dict(type='text',text=g['head']+'\n'),dict(type='image'),dict(type='text',text=g['tail'])])]
    text=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
    with Image.open(src) as image:
        im=fv.present(image.convert('RGB'))
    inp=proc(images=[im],text=[text],add_special_tokens=False,return_tensors='pt')
    ids=inp.input_ids[0]
    grid=inp.image_grid_thw
    xyz=rope(proc,ids,grid,attention_mask=torch.ones_like(ids))
    assert int(grid.prod())//4==int((ids==proc.image_token_id).sum())==im.width*im.height//1024
    assert xyz.shape==(3,len(ids)) and (xyz[:,-1]==xyz.max()).all()
    rows=g['rows']
    assert len(rows)==8
    selected=[]
    for i,r in enumerate(rows):
        assert r['c'] and r['b'] and len(set(r['b']+r['c']))==len(r['b']+r['c'])
        for a,f in enumerate(['c','b']):
            for k in r[f]:
                assert 0<k<len(r['req'])
                selected.append((i,k,i*2+a))
    x=torch.nn.utils.rnn.pad_sequence([torch.tensor(r['req']) for r in rows],
            batch_first=True,padding_value=proc.tokenizer.pad_token_id)
    pos=(torch.arange(x.shape[1])+int(xyz.max())+1)[None,None,:].expand(3,8,-1)
    kw=dict(input_ids=ids[None].cuda(),position_ids=xyz[:,None].cuda(),
            pixel_values=inp.pixel_values.cuda(),image_grid_thw=grid.cuda(),return_dict=True)
    return kw,x.cuda(),pos.cuda(),torch.tensor(selected,device='cuda').T

def clock():
    torch.cuda.synchronize()
    return time.monotonic()

def compute(net,proc,g,src,verify):
    t0=clock()
    kw,x,pos,(i,k,owner)=prepare(g,src,proc)
    end=torch.tensor([len(r['req'])-1 for r in g['rows']],device='cuda')
    t1=clock()
    kv=net.model(**kw,attention_mask=torch.ones_like(kw['input_ids']),use_cache=True).past_key_values
    kv.batch_repeat_interleave(8)
    # Causal attention: no right padding is ever used as a predictor or target.
    h=net.model.language_model(input_ids=x,position_ids=pos,past_key_values=kv,
            use_cache=True,return_dict=True).last_hidden_state
    del kv
    z=h[i,k-1]
    y=x[i,k]
    m=F.one_hot(owner,16).T.float()
    c,b=m[0::2],m[1::2]
    w=torch.stack([c,b,c+b])
    req=h[torch.arange(8,device='cuda'),end].double()
    t2=clock()
    logits=net.lm_head(z).float()
    logits[:,151655]-=100.
    lp=logits.log_softmax(-1)
    del logits
    chosen=lp.gather(1,y[:,None]).flatten()
    p=lp.exp_()
    t3=clock()
    raw=gram(z.float(),p,y,w)
    assert torch.isfinite(raw).all() and (raw[:,:6].diagonal(dim1=-2,dim2=-1)>0).all()
    t4=clock()
    check=None
    if verify:print('phase',t1-t0,t2-t1,t3-t2,t4-t3)
    if verify:
        # Recompute the shortest sibling with its original image and no KV/padding.
        j=int(end.argmin())
        n=int(end[j])+1
        size=kw['input_ids'].size(1)
        kw['input_ids']=torch.cat([kw['input_ids'],x[j:j+1,:n]],-1)
        kw['position_ids']=torch.cat([kw['position_ids'],pos[:,j:j+1,:n]],-1)
        direct=net.model(**kw,attention_mask=torch.ones_like(kw['input_ids']),use_cache=False).last_hidden_state[0,size+k[i==j]-1]
        cs=F.cosine_similarity(direct.float(),z[i==j].float())
        s=net.lm_head(direct).float()
        s[:,151655]-=100.
        de=(s.log_softmax(-1).gather(1,y[i==j,None]).flatten()-chosen[i==j]).abs()
        check=dict(row=j,n=len(cs),cos_min=cs.min().item(),cos_mean=cs.mean().item(),
                   lp_mae=de.mean().item(),lp_max=de.max().item())
        assert check['cos_mean']>.99 and check['lp_mae']<.1,check
    return dict(index=g['index'],step=g['step'],q=g['q'],length=w.sum(2).tolist(),
                avg_lp=(((c+b)@chosen)/(c+b).sum(1)).tolist(),raw=raw.tolist(),
                request=cosine(req@req.T).tolist(),check=check,sec=[t1-t0,t2-t1,t3-t2,t4-t3])

@torch.inference_mode()
def main():
    rank=int(sys.argv[1])
    groups=sorted([g for f in (home/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open())],
                key=lambda g:(g['step'],g['q']))
    paths=json.loads((home/'sources.json').read_text())
    assert len(groups)==len(set(g['index'] for g in groups))==787 and len(paths)==780
    proc=AutoProcessor.from_pretrained(os.environ['MODEL'],local_files_only=True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.enable_cudnn_sdp(False)
    start=clock()
    net=Qwen3VLForConditionalGeneration.from_pretrained(os.environ['MODEL'],local_files_only=True,
        dtype=torch.bfloat16,attn_implementation='sdpa').requires_grad_(False).eval().cuda()
    from patch import patch_to_linear
    patch_to_linear(net)
    import faulthandler
    faulthandler.dump_traceback_later(6,repeat=True)
    print('loaded',torch.cuda.get_device_name(),torch.__version__,clock()-start)
    with open(f'receipts/data{rank}.jsonl','w') as out:
        for j,g in enumerate(groups[rank::2]):
            row=compute(net,proc,g,paths[g['fam']],j%50==0)
            if j==0:faulthandler.cancel_dump_traceback_later()
            print(json.dumps(row,allow_nan=False),file=out,flush=True)
            if j%25==0:print(j,clock()-start,row['check'])
    print('DONE',j+1,clock()-start,torch.cuda.max_memory_allocated())
if __name__=='__main__':main()
