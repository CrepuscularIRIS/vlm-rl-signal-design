from nine import *
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText
def neutral(s,k):
 t=clone(s);ix=0
 for msg in t.msgs:
    if msg['role']!='assistant':continue
    ix+=1
    a=proto.parse_step(msg['content'])
    assert a['kind']=='grounding'
    src=a['source']
    payload=json.dumps(dict(bbox_2d=a['bbox'],source=src),separators=(',',':'))
    msg['content']=f'<think>\nStep {ix} | locate\nI will inspect this region for the requested detail [{src}].\n</think>\n<grounding>'+payload+'</grounding>'
 assert ix==k
 return t
def gray(s):
 t=clone(s);t.images[-1]=Image.new('RGB',s.images[-1].size,(128,128,128));return t
def loadmodel():
 return AutoModelForImageTextToText.from_pretrained(os.environ['SFT'],torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',local_files_only=True).to('cuda').eval()
def inputs(st,p):
 text,req,n,keep=prepare(st,p,'latest')
 b=len(st.case['images']);k=st.env.crops
 assert list(keep)==list(range(b))+([b+k-1] if k else [])
 x=p(images=req['multi_modal_data']['image'],text=[text],return_tensors='pt',add_special_tokens=False)
 assert x.input_ids.shape[1]==n
 return x.to('cuda'),n,list(keep)
@torch.inference_mode()
def calc(x,items,model):
 result={}
 for j in range(0,len(items),max(1,22000//x.input_ids.shape[1])):
    batch=items[j:j+max(1,22000//x.input_ids.shape[1])]
    size=max(len(a['ids']) for a in batch)
    m=len(batch)
    ids=torch.cat([x.input_ids.expand(m,-1),torch.tensor([a['ids']+[0]*(size-len(a['ids'])) for a in batch],device='cuda')],1)
    assert ids.shape[1]<=32768
    z=model(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=x.pixel_values.repeat(m,1),image_grid_thw=x.image_grid_thw.repeat(m,1),use_cache=False,logits_to_keep=size+1).logits.float()
    for a,l in zip(batch,z):
        d=result.setdefault(a['name'],{})
        def lp(j,num):
            ids=torch.tensor(a['ids'][j:j+num],device='cuda')
            return -torch.nn.functional.cross_entropy(l[j:j+num],ids).item()
        if 'wrapped' in a:d['lwrap']=lp(a['wrapped'],len(a['ids'])-a['wrapped'])
        if 'mc' in a:
            v=l[a['mc']][a['options']].double()
            d.update(logits=v.tolist(),target=a['target'],lg=v.log_softmax(0)[a['target']].item())
        if 'short' in a:d.update(lg=lp(a['short'],a['length']),seg=a['segmented'])
        if 'action' in a:
            r=l[a['action']].clone()
            r[151655]-=100
            d.update(action=(r/.7).softmax(0)[a['words']].tolist(),a1=r.softmax(0)[5266].item(),word=r[a['words']].tolist())
 assert all('lg' in d and 'lwrap' in d for d in result.values())
 return result
def work(rank):
 p=getproc();model=loadmodel();t0=time.time()
 for i,c in list(enumerate(J('nine.json')))[rank::4]:
    out=outpath(i,'features')
    if out.exists():continue
    rec=J(outpath(i,'episodes'));assert rec['uid']==c['uid']
    res=[]
    for tr in rec['rows']:
        for k,s in enumerate(restore(c,tr,p)):
            rep=tr['rep']
            if k==0 and rep:continue
            x,n,keep=inputs(s,p)
            if k<len(tr['turns']):assert keep==tr['turns'][k]['keep'] and n==tr['turns'][k]['nt']
            d=dict(k=k,rep=rep,keep=keep,n=n)
            heads=templates(k);base=list(make(p.tokenizer,k,c,{'G0':heads['G0']}))
            if rep<2:
                d.update(calc(x,list(make(p.tokenizer,k,c,heads)),model))
                if k:
                    for name,fn in [('grey',gray),('neutral',lambda s:neutral(s,k))]:
                        v,_,ke=inputs(fn(s),p);assert ke==keep
                        d[name]=calc(v,base,model)['G0']
            else:d.update(calc(x,base,model))
            res.append(d)
    assert len(res)==1+sum(tr['n'] for tr in rec['rows'])
    save(out,res)
    print(i,c['uid'],len(res),round(time.time()-t0,2),flush=True)
if __name__=='__main__':work(int(sys.argv[1]))
