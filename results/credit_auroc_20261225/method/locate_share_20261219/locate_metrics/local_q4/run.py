from preflight import *
import time,hashlib,sys,torch,transformers
import faulthandler
from transformers import Qwen3VLForConditionalGeneration
def tasks():
    data=json.load(open('blind.json'))
    qs,acts,pairs=data['qs'],data['calls'],data['pa']
    def put(key,parts,short=False):
        return dict(key=key,parts=parts,short=short)
    def area(a):
        x,y,r,b=acts[a]['rect']
        return (r-x)*(b-y)
    def ratio(z):
        _,a,b=z
        return max(area(a),area(b))/max(1,min(area(a),area(b)))
    for j,q in enumerate(qs):
        _,a,b=max([z for z in pairs if z[0]==j],key=ratio)
        for k,(x,y) in enumerate([(a,b),(b,a)]):
            yield put(['ctrl',j,k,int(area(x)>area(y))],['Panel A:',acts[x]['marked'],'Panel B:',acts[y]['marked'],'Which panel has a larger yellow rectangle by area? Output just A or B.'])
    for idx,(j,a,b) in enumerate(pairs):
        q=qs[j]
        for k,(x,y) in enumerate([(a,b),(b,a)]):
            for cond in ('real','blur'):
                yield put(['pick',idx,k,cond],['Your task is to choose the next zoom, NOT to answer the underlying question. Question: '+q['q']+'\nFirst request note: '+q['cap']+'\nFirst returned view:',q[cond],'You can inspect one more region. The two yellow frames below show alternative crops of the same original image.\nRegion A:',acts[x]['marked'],'Region B:',acts[y]['marked'],'Which region should you inspect at high resolution to best answer the question? Output only the letter of the region, A or B.'])
    for j,q in enumerate(qs):
        for cond in ('real','blur'):
            for a,mode in [('none','now')]+([(a,m) for a,v in acts.items() if v['j']==j for m in ['uniform','orig']] if cond=='real' else []):
                parts=['Question: '+q['q']+'\nOriginal overview:',q['overview'],'First request note: '+q['cap']+'\nFirst returned view:',q[cond]]
                if mode!='now':
                    body=acts[a]['cap'] if mode=='orig' else 'Inspect this region of the original image.'
                    parts+=['Second request note: '+body+'\nSecond returned view:',acts[a]['tile']]
                short=q['kind']=='short'
                parts+=['Give only the short answer, without explanation.' if short else 'Answer the question. Output only the correct option letter.']
                yield put(['read',j,cond,a,mode],parts,short)
def main():
    assert open('weight_check.log').read().count(': OK')==14
    items=list(tasks());assert len(items)==1668
    p=processor()
    if '--check' in sys.argv:
        for i in [0,74,1286,1666]: print(i,encode(p,items[i:i+2]).input_ids.shape)
        print('READY',len(items));return
    start=time.monotonic()
    model=Qwen3VLForConditionalGeneration.from_pretrained(P,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    print('model loaded',torch.cuda.get_device_name(),torch.__version__,transformers.__version__,time.monotonic()-start)
    faulthandler.dump_traceback_later(12,repeat=True)
    # One input patch per Conv3d kernel: flatten the patch with C,T,H,W in the original order.
    patch=model.model.visual.patch_embed
    proj=patch.proj
    assert proj.kernel_size==proj.stride==(2,16,16) and proj.padding==(0,0,0) and proj.groups==1 and proj.dilation==(1,1,1)
    def linear_patch(hidden_states):
        return torch.nn.functional.linear(hidden_states.reshape(-1,1536).to(proj.weight.dtype),proj.weight.flatten(1),proj.bias)
    v=encode(p,items[:1]).pixel_values[:32].to(dtype=torch.bfloat16).float()
    w=proj.weight.detach().cpu().float()
    bias=proj.bias.detach().cpu().float()
    ref=torch.nn.functional.conv3d(v.view(-1,3,2,16,16),w,bias,stride=proj.stride).flatten(1)
    actual=torch.nn.functional.linear(v,w.flatten(1),bias)
    torch.testing.assert_close(ref,actual,atol=2e-5,rtol=2e-5)
    patch.forward=linear_patch
    print('patch projection max error (cpu fp32)',(actual-ref).abs().max().item())
    path=Path('answers.jsonl')
    done=set()
    if path.exists():
        for line in path.open():done.add(tuple(json.loads(line)['key']))
    with torch.inference_mode(),path.open('a') as fp:
        for group in ('ctrl','pick','read','short'):
            tasks0=[r for r in items if ('short' if r['short'] else r['key'][0])==group]
            size=4 if group=='short' else 8
            for i in range(0,len(tasks0),size):
                batch=tasks0[i:i+size]
                if all(tuple(r['key']) in done for r in batch):continue
                inputs=encode(p,batch).to('cuda')
                if i==0:print("encoded",group,inputs.input_ids.shape,inputs.pixel_values.shape)
                seed=20261219+items.index(batch[0])
                torch.manual_seed(seed)
                n=inputs.input_ids.shape[-1]
                if group=='short':
                    seq=model.generate(**inputs,do_sample=True,num_return_sequences=4,temperature=.7,top_k=0,top_p=1.,max_new_tokens=16)
                    text=p.batch_decode(seq[:,n:],skip_special_tokens=True)
                    text=[text[t:t+4] for t in range(0,len(text),4)]
                else:
                    last=model(**inputs,logits_to_keep=1,use_cache=False).logits[:,-1].float()
                    pred=torch.cat([last.argmax(-1,keepdim=True),torch.multinomial((last/.7).softmax(-1),4,replacement=True)],1).tolist()
                    text=[[p.decode([t],skip_special_tokens=True) for t in ids] for ids in pred]
                for r,out in zip(batch,text,strict=True):
                    if tuple(r['key']) in done:continue
                    record=dict(key=r['key'],seed=seed,padded=n,draws=out[-4:],greedy=out[0] if len(out)==5 else None)
                    print(json.dumps(record,ensure_ascii=False),file=fp)
                fp.flush()
                if group=="ctrl" and i==0:faulthandler.cancel_dump_traceback_later()
                if i%60==0 or i+size>=len(tasks0):print(group,i+len(batch),len(tasks0),round(time.monotonic()-start,1),torch.cuda.max_memory_allocated()//2**20)
    print('finished',time.monotonic()-start)
if __name__=='__main__':main()
