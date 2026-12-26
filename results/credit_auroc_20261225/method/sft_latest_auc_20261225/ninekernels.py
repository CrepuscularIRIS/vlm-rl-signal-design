from ninefeatures import *
import kernels,re
import torch.nn.functional as F
def fields(tok,ids):
    raw=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    t=tok(raw,return_offsets_mapping=True,add_special_tokens=False)
    offsets=t.offset_mapping
    if t.input_ids!=ids:
        # Noncanonical segmentations must retain the true sampled IDs.
        offsets=[];pos=0
        for j in range(1,len(ids)+1):
            part=tok.decode(ids[:j],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            end=len(part.rstrip('\ufffd'))
            if end<pos or not raw.startswith(part[:end]):return None
            offsets.append((pos,end));pos=end
        assert pos==len(raw)
    ca=re.search(r'Step\s+1\s*\|[^\n]*\n\s*(.*?)\s*</think>',raw,re.S)
    bb=re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]',raw)
    if not ca or not bb:return None
    def pick(m,rg):
        a,b=m.span(1)
        return [i for i,(x,y) in enumerate(offsets) if a<y and b>x and re.search(rg,raw[max(x,a):min(y,b)])]
    c,b=pick(ca,r'\S'),pick(bb,r'[0-9.]')
    if not c or not b or max(c)>=min(b):return None
    return c,b
@torch.inference_mode()
def features(m,p,c,r):
 y=[a['Y'] for a in r]
 if min(sum(y),8-sum(y))<2 or min(a['n'] for a in r)==0:return {'reason':'eligibility'}
 tok=p.tokenizer
 req=[a['turns'][0]['ids'] for a in r]
 mask=[fields(tok,t) for t in req]
 if not all(mask):return {'reason':'tokenization'}
 s=start(c);x,n,_=inputs(s,p)
 hh=[];yy=[];which=[];vec={key:[] for key in ['caption_end','before_bbox','after_bbox','request_end','observe','visualLM','main','deep','color']}
 for j,a in enumerate(r):
    t=req[j];ids=torch.cat([x.input_ids,torch.tensor([t],device='cuda')],1)
    h=m.model(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=x.pixel_values,image_grid_thw=x.image_grid_thw,use_cache=False).last_hidden_state[0,n-1:]
    ca,bb=mask[j]
    for key,k in zip(list(vec)[:4],[ca[-1]+1,bb[0],bb[-1]+1,len(t)]):vec[key].append(h[k].float())
    hh.append(h[ca+bb].float());yy.extend(t[jj] for jj in ca+bb);which.extend([j*2]*len(ca)+[j*2+1]*len(bb))
    st=next(itertools.islice(restore(c,a,p),1,2))
    v,ns,keep=inputs(st,p)
    states=m.model(input_ids=v.input_ids,attention_mask=torch.ones_like(v.input_ids),pixel_values=v.pixel_values,image_grid_thw=v.image_grid_thw,use_cache=False).last_hidden_state[0]
    nv=int(v.image_grid_thw[-1].prod())//4
    vec['observe'].append(states[-1].float())
    vec['visualLM'].append(states[v.input_ids[0]==p.image_token_id][-nv:].float().mean(0))
    main,deep=m.model.get_image_features(v.pixel_values[-4*nv:],v.image_grid_thw[-1:])
    vec['main'].append(main[-1].float().mean(0));vec['deep'].append(deep[-1].float().mean(0))
    vec['color'].append(torch.tensor(st.images[-1].resize((1,1)).getpixel((0,0)),device='cuda').float())
 gram={}
 for key,vl in vec.items():
    a=torch.stack(vl).double();gram[key]=(a@a.T).tolist()
 h=torch.cat(hh);yids=torch.tensor(yy,device='cuda')
 sel=F.one_hot(torch.tensor(which,device='cuda'),16).T.float()
 w=torch.stack([sel[::2],sel[1::2],sel[::2]+sel[1::2]])
 res={}
 for temp in [1.,.7]:
    z=m.lm_head(h.to(dtype=m.lm_head.weight.dtype)).float()
    z[:,151655]-=100
    lp=(z/temp).log_softmax(-1)
    avg=(w@lp.gather(1,yids[:,None]).flatten())/w.sum(-1)
    raw=kernels.gram(h,lp.exp_(),yids,w)
    assert torch.isfinite(raw).all()
    diff=raw[:,5]-raw[:,3]-raw[:,4]+raw[:,6]+raw[:,6].transpose(-2,-1)
    err=(diff.abs().amax((1,2))/raw[:,3].abs().amax((1,2))).max().item()
    assert err<.001
    res[str(temp)]=dict(lp=avg.tolist(),gram=raw.tolist(),err=err)
 return dict(y=y,mask=mask,vec=gram,stats=res)
def work2(rank):
 p=getproc();m=loadmodel();t0=time.time()
 for i,c in list(enumerate(J('nine.json')))[rank::4]:
    out=outpath(i,'kernels')
    if out.exists():continue
    q=features(m,p,c,J(outpath(i,'episodes'))['rows'])
    save(out,q);print(i,q.get('reason','ok'),round(time.time()-t0,1),flush=True)
if __name__=='__main__':work2(int(sys.argv[1]))
