from prep import *
import time,torch,transformers,os
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from concurrent.futures import ThreadPoolExecutor
from patch import patch_to_linear
from heads import templates,make
tag=sys.argv[1]
start=time.monotonic()
print(tag,torch.__version__,transformers.__version__,torch.cuda.get_device_name(),MODEL[tag])
proc=AutoProcessor.from_pretrained(MODEL[tag],local_files_only=True)
tok=proc.tokenizer
net=Qwen3VLForConditionalGeneration.from_pretrained(MODEL[tag],dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False).cuda()
patch_to_linear(net)
def enc(s):return tok.encode(s,add_special_tokens=False)
def package(s,im):
 x=proc(images=im,text=[s],return_tensors='pt',add_special_tokens=False)
 pos=net.model.get_rope_index(x.input_ids,x.image_grid_thw)[0]
 assert pos.max()==pos[0,0,-1]
 return (x.input_ids,pos,x.pixel_values,x.image_grid_thw)
def go(z,state=None,tail=None):
 x,pos,v,grid=z;kv=None
 if state:
    kv,n,offset=state
    kv.crop(n);pos=pos+offset
 end=int(pos.max())+1
 if tail:
    x=torch.cat([x,torch.tensor([tail])],1)
    pos=torch.cat([pos,torch.arange(end,end+len(tail))[None,None].expand(3,1,-1)],2)
 y=net.model(input_ids=x.cuda(),position_ids=pos.cuda(),pixel_values=v.cuda(),image_grid_thw=grid.cuda(),past_key_values=kv,use_cache=True,return_dict=True)
 return y.last_hidden_state[0],(y.past_key_values,y.past_key_values.get_seq_length()-len(tail or []),end)
def qdef(k,c):
 a,=[z for z in make(tok,k,c,{'G0':templates(k)['G0']}) if 'short' in z or 'mc' in z]
 a.update(action=len(enc(f'<think>\nStep {k+1} |')),words=[enc(' '+s)[0] for s in ['locate','re_examine','fallback','commit','abstain']])
 st=a.get('mc',a.get('short'));n=a.get('length',1)
 a.update(st=st,n=n,tail=a['ids'][:st+n-1]);return a
def read(h,q):
 z=h[-len(q['tail']):];start=q['st']-1
 lg=net.lm_head(z[[q['action']-1]+list(range(start,start+q['n']))]).float()
 cm=lg[0,q['words']].softmax(0)[3].item()
 if 'mc' in q:
    p=lg[1,q['options']].double().softmax(0)
    return dict(g=p[q['target']].item(),p=p.tolist(),commit=cm)
 y=q['ids'][q['st']:q['st']+q['n']]
 lp=lg[1:].log_softmax(-1)[range(len(y)),y].mean().item()
 return dict(g=__import__('math').exp(lp),p=None,commit=cm)
def ll(h,txt):
 ids=enc(txt);assert tok.decode(ids)==txt
 n=len(ids);assert n<700
 z=net.lm_head(h[:n-1]).float().log_softmax(-1)[range(n-1),ids[1:]]
 t=tok(txt,return_offsets_mapping=True,add_special_tokens=False).offset_mapping
 m=[i-1 for i,(l,r) in enumerate(t) if i and l>=txt.index('<grounding>') and txt[l:r].strip().isdigit()]
 return [z.mean().item(),z[m].mean().item() if m else z.mean().item()]
def group(i,data):
 init,bridge,im,lo,out,c=data
 qs=[qdef(k,c) for k in range(3)]
 x0=package(init,[im[0]])
 h,s0=go(x0,tail=qs[0]['tail']);g0=read(h,qs[0])
 atom='<|vision_start|><|image_pad|><|vision_end|>'
 assert bridge.count(atom)==1 and init.count(atom)==1
 clean_bridge=bridge.replace(atom,'')
 lp={}
 for im1,code in [(lo,'low'),(im[1],'ll')]:
    h,s1=go(package(bridge,[im1]),s0,qs[1]['tail']);g1=read(h,qs[1])
    for j,raw,*_ in out:
        s1[0].crop(s1[1]);ids=torch.tensor([enc(raw)],device='cuda')
        pos=torch.arange(s1[2],s1[2]+ids.size(1),device='cuda')[None,None].expand(3,1,-1)
        hh=net.model.language_model(input_ids=ids,position_ids=pos,past_key_values=s1[0],use_cache=True,return_dict=True).last_hidden_state[0]
        lp[j,code]=ll(hh,raw)
 arr=[];check=None
 for j,raw,clean,r,im2,key in out:
    values={}
    for typ,req in [('raw',raw),('clean',clean)]:
        z=package(clean_bridge+req+r,[im2]);h,_=go(z,s0,qs[2]['tail'])
        values[typ]=read(h,qs[2])
        if typ=='raw':
            values.update(ll=lp[j,'ll'],low=lp[j,'low'])
            if check is None and (i<5 or i%16==0):
                x=package(init+clean_bridge+req+r,[im[0],im2])
                assert x[0].shape[1]==s0[1]+z[0].shape[1] and torch.equal(x[0][0,s0[1]:],z[0][0])
                assert torch.equal(x[1][:,:,s0[1]:],z[1]+s0[2])
                v,_=go(x,tail=qs[2]['tail']);v2=read(v,qs[2])
                check=abs(v2['g']-values['raw']['g'])
                if check>=.06:print('AUDIT discrepancy',i,check,values['raw']['g'],v2['g'])
    arr.append(dict(j=j,key=key,**values))
 return dict(i=i,uid=c['uid'],g0=g0,g1=g1,arr=arr,check=check)
@torch.inference_mode()
def main():
 fn=O/(tag+'.jsonl')
 have={x['i'] for x in map(json.loads,fn.open())} if fn.exists() else set()
 for a in panel:
    for k in range(3):
        q=qdef(k,cases[a['uid']]['case'])
        assert q['n']>0 and q['st']>0
 todo=[i for i in range(152) if i not in have]
 if not todo:return
 with ThreadPoolExecutor(1) as pool,fn.open('a',buffering=1) as f:
    fut=pool.submit(rows,todo[0],tag)
    for k,i in enumerate(todo):
        d=fut.result()
        if k+1<len(todo):fut=pool.submit(rows,todo[k+1],tag)
        t=time.monotonic()
        z=group(i,d)
        z.update(sec=time.monotonic()-t,mem=torch.cuda.max_memory_allocated()/2**30)
        f.write(json.dumps(z)+'\n')
        print(i,len(z['arr']),round(z['sec'],2),round(time.monotonic()-start,1),round(z['mem'],2),z['check'])
 print('done')
main()
