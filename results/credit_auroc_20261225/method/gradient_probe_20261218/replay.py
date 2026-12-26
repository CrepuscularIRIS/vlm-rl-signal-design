"""Matched teacher-forced actor readout. No graph, no sampling, no optimizer."""
import time,sys,os,hashlib,json
from pathlib import Path
start=time.monotonic()
import torch,numpy as np
from panel import proc,pool,tok,wi,env
from caption_contracts import positions_for_sequence,validate_images
from transformers import Qwen3VLForConditionalGeneration
from verl.utils.dataset import process_image

rank=int(sys.argv[1])
def model_at(key):
    net=Qwen3VLForConditionalGeneration.from_pretrained(os.environ[key],local_files_only=True,dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval().requires_grad_(False).cuda()
    assert not any(p.requires_grad for p in net.parameters())
    return net
def encode(m,x):
    a=pool[m['uid']];e=env.CropEnv(a['images'][0])
    msg=[dict(role='system',content=env.proto.SYSTEM),dict(role='user',content=[dict(type='text',text=a['env_head']+'\n'),dict(type='image'),dict(type='text',text=a['env_tail'])])]
    text=proc.apply_chat_template(msg,add_generation_prompt=True,tokenize=False)
    ims=[process_image(e.images[0],65536,2000000)]
    ids=proc(images=ims,text=[text],add_special_tokens=False,return_tensors='pt').input_ids[0].tolist()
    root=len(ids)
    for k,s in enumerate(x['segments']):
        if k%2==0 and k//2<m['T']:
            t=k//2+1
            assert e.step(env.proto.parse_step(tok.decode(s['token_ids'],skip_special_tokens=True).strip()))
            assert list(e.boxes[t])==x['delivered_boxes_abs'][t]
            ims.append(process_image(e.images[t],65536,2000000))
        ids+=s['token_ids']
    grid=proc.image_processor(images=ims,return_tensors='pt')
    shape=grid.image_grid_thw.tolist()
    assert len(validate_images(ids,shape,proc))==1+m['T'] and len(ids)<=32768
    selected=[];meta=[]
    for f in m.pop('fs'):
        for field in ['act','caption','box','answer']:
            if field not in f:continue
            ps=f[field]
            assert len(ps)>0
            meta.append([field,f['t'],f['word'],len(ps),f.get('boundary',False)])
            selected.extend(ps)
    assert selected==sorted(set(selected))
    m.update(fields=meta,length=len(ids),root=root,hash=hashlib.sha256(np.array(ids,dtype='<i4').tobytes()).hexdigest())
    it=torch.tensor([ids],device='cuda')
    ix=torch.tensor(selected,device='cuda')+root
    xyz=positions_for_sequence(proc,ids,shape,3).unsqueeze(1).cuda()
    return dict(input_ids=it,position_ids=xyz,attention_mask=torch.ones_like(it),use_cache=False,**grid.to('cuda'),return_dict=True),ix
def stats(net,kw,ix,check=False):
    result=[]
    h=net.model(**kw).last_hidden_state[0]
    for p in ix.split(256):
        y=kw['input_ids'][0,p,None]
        logits=net.lm_head(h[p-1]).float()
        lp=logits.log_softmax(-1)
        chosen=lp.gather(1,y).squeeze(1)
        prob=lp.exp()
        cont=prob[:,wi[:3]].sum(1); stop=prob[:,wi[3:]].sum(1)
        prob.scatter_add_(1,y,-torch.ones_like(y,dtype=prob.dtype))
        w=prob.square().sum(1)
        if check:
            ref=logits[:5].double().log_softmax(-1)
            wref=1-2*ref.gather(1,y[:5]).exp().squeeze(1)+ref.exp().square().sum(1)
            torch.testing.assert_close(w[:5].double(),wref,rtol=1e-5,atol=2e-6)
            torch.testing.assert_close(chosen[:5].double(),ref.gather(1,y[:5]).squeeze(1),rtol=1e-5,atol=5e-6)
        result.append(torch.stack([chosen,w,cont,stop],1))
    return torch.cat(result)
@torch.inference_mode()
def main():
    before,after=model_at('old'),model_at('model')
    v1,v2=[net.model.visual.state_dict() for net in [before,after]]
    assert v1.keys()==v2.keys() and all(torch.equal(v1[k],v2[k]) for k in v1)
    assert not torch.equal(before.model.language_model.layers[0].self_attn.q_proj.weight,after.model.language_model.layers[0].self_attn.q_proj.weight)
    torch.cuda.synchronize();tic=time.monotonic()
    records=[];results=[];total=0;recheck=0
    print('frozen, identical vision tensors',len(v1),'loaded',round(tic-start,2),flush=True)
    for i,line in enumerate(open(f'panel{rank}.jsonl')):
        m,x=json.loads(line)
        kw,ix=encode(m,x)
        vision=before.model.get_image_features(kw['pixel_values'],kw['image_grid_thw'])
        def reuse(*args,**kwargs):return vision
        for model in (before,after):model.model.get_image_features=reuse
        l=stats(before,kw,ix,i==0)
        r=stats(after,kw,ix,i==0)
        for model in (before,after):del model.model.get_image_features
        if i==0:
            ref=stats(after,kw,ix)
            recheck=(ref-r).abs().max().item()
            assert recheck<1e-5
            print('recheck',recheck,flush=True)
        arr=torch.cat([l,r],1).cpu().numpy()
        assert np.isfinite(arr).all() and (arr[:,[1,5]]>=0).all() and (arr[:,[1,5]]<=2.00001).all()
        results.append(arr);records.append(m);total+=len(arr)
        if i%20==0:print('at',i+1,m['uid'],total,round(time.monotonic()-tic,2),flush=True)
        del kw,ix,vision,l,r
    elapsed=time.monotonic()-tic
    stats_out=dict(sec=elapsed,load=tic-start,peakGB=torch.cuda.max_memory_allocated()/1e9,n=len(records),tokens=total,rank=rank,vision=len(v1),recheck=recheck)
    np.savez_compressed(f'result{rank}.npz',meta=json.dumps(records,allow_nan=False),data=np.concatenate(results),timing=json.dumps(stats_out))
    print('DONE',stats_out,flush=True)
main()
