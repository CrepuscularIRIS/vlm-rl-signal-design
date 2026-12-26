import os,sys,time,json,hashlib,copy
from pathlib import Path
from types import SimpleNamespace as NS
from concurrent.futures import ThreadPoolExecutor
import lgpu as g
def keyrank(rid,seed):
 return hashlib.sha256((rid+'/'+str(seed)).encode()).digest()
def order(rid,keys):
 a,b=([keys[j] for j in sorted(range(l,l+4),key=lambda j:keyrank(rid,j))] for l in (0,4))
 if keyrank(rid,10)[0]%2:a,b=b,a
 v=[a[0],b[0],b[1],a[1],b[2],a[2],a[3],b[3]]
 return list(dict.fromkeys(v))
src=Path('.')
def enc(t):return g.tok.encode(t,add_special_tokens=False).ids
def clone(e):
 z=copy.copy(e)
 for k in ['images','boxes','available']:setattr(z,k,list(getattr(e,k)))
 return z
def receive(r,tail):
 return ('' if tail==151645 else '<|im_end|>')+'\n<|im_start|>user\n'+r['head']+'\n<|vision_start|><|image_pad|><|vision_end|>'+r['tail']+'<|im_end|>\n<|im_start|>assistant\n'
def state(i,a):
 e=g.env(a);rid=a['id']
 p=json.loads((src/'prop'/(rid+'.json')).read_text())['res']
 old=json.loads((src/'metadata'/(rid+'.json')).read_text())['meta']
 assert len(old)==len(p)==8
 jobs={};keys=[]
 for j,(v,m) in enumerate(zip(p,old)):
    z,err=g.parse(g.txt(v),a['k'],e.available)
    if m['kind']=='invalid':
        keys.append('done'+str(j));continue
    assert not err and v['finish']=='stop'
    ec=clone(e);k=a['k'];ids=a['ids']
    if m['kind']=='stop':
        assert z['kind']=='answer'
        if mode=='actor':keys.append('done'+str(j));continue
        key='stop'
    else:
        assert m['kind']=='crop'
        r=ec.step(z);assert r
        s=z['source']
        clean=f'<think>\nStep {k+1} | locate\nI inspect the selected region ['+s+'].\n</think>\n<grounding>'+json.dumps(dict(bbox_2d=z['bbox'],source=s))+'</grounding>'
        rec=receive(r,0)
        key=g.sha((clean+rec).encode());assert key==m['key']
        if mode=='actor':
            ids=ids+v['ids']+enc(receive(r,v['ids'][-1]))
            key=g.sha(str(ids).encode())
        else:ids=ids+enc(clean+rec)
    keys.append(key)
    if key in jobs:continue
    forced=g.ask(ids,ec.images)['prompt_token_ids']
    assert len(ec.images)==ids.count(151655) and forced.count(151655)==2
    if ec.remaining==0:assert forced==g.req(ids,ec.images)['prompt_token_ids']+enc(g.pref(6))
    jobs[key]=(ec,ids,forced)
 return i,rid,a['fam'],keys,jobs
def prep(batch):return [state(*item) for item in batch]
def new(i,fam,key,j,e,ids,forced,arm,rep):
 force=arm=='force'
 pre=enc(g.pref(e.crops+1)) if force else []
 return NS(i=i,key=key,arm=arm,rep=rep,ids=forced[:] if force else ids[:],e=clone(e),pref=pre,base=e.crops,trace=[],end='',seed=510000000+(mode=='actor')*3000000+i*10000+j*100+rep*10,fam=fam)
def apply(s,seq,finish,seed):
 t=dict(ids=seq,finish=finish,seed=seed,pre=bool(s.pref),order=s.order);s.trace.append(t)
 txt=g.tok.decode(s.pref+seq,skip_special_tokens=False).removesuffix('<|im_end|>').removesuffix('<|endoftext|>').strip()
 e=s.e;z,err=g.parse(txt,e.crops,e.available,s.arm=='force')
 if finish!='stop':s.end='length';return
 if err:s.end='invalid';return
 if z['kind']=='answer':s.end='answer';return
 if s.arm=='force' or e.remaining==0:s.end='invalid';return
 r=e.step(z)
 if not r:s.end='invalid';return
 s.pref=enc(g.pref(6)) if not e.remaining else []
 s.ids=s.ids+seq+enc(receive(r,seq[-1]))+s.pref
def run(previous=None):
 global mode
 from tokenizers import Tokenizer
 mode=sys.argv[1];rank=int(sys.argv[2])
 path=os.environ['B16' if mode=='actor' else 'SFT']
 g.tok=Tokenizer.from_file(path+'/tokenizer.json');g.enc=enc
 assert enc('<|im_end|>')==[151645]
 a=json.loads((src/'local_inputs.json').read_text());assert len(a)==249
 root=Path(mode);root.mkdir(exist_ok=True)
 items=[(i,v) for i,v in enumerate(a) if (mode=='cpu' or i%1==rank) and not (root/(v['id']+'.json')).exists()]
 if mode=='cpu':
    for mode in ['sft','actor']:
        total=0
        for i,v in items:
            d=state(i,v);total+=len(d[-1])
        print('validated',mode,len(items),total,flush=True)
    return
 if not items:return
 from vllm import LLM,SamplingParams
 eng=previous or LLM(model=path,dtype='bfloat16',max_model_len=32768,max_num_seqs=128,max_num_batched_tokens=24576,gpu_memory_utilization=.82,limit_mm_per_prompt={'image':2,'video':0},enable_prefix_caching=True,disable_log_stats=True,seed=20261224,mm_processor_cache_gb=6,enforce_eager=False,generation_config='vllm')
 batches=[items[i:i+2] for i in range(0,len(items),2)]
 tic=time.monotonic()
 with ThreadPoolExecutor(1) as pool:
    fut=pool.submit(prep,batches[0])
    for bi,batch in enumerate(batches):
        block=fut.result()
        if bi+1<len(batches):fut=pool.submit(prep,batches[bi+1])
        states=[]
        for i,rid,fam,keys,jobs in block:
            for key in order(rid,keys):
                if key not in jobs:continue
                j=list(jobs).index(key)
                e,ids,forced=jobs[key]
                arms=['force'] if key=='stop' or e.remaining==0 else ['force','free']
                if keyrank(rid,'arm'+str(j))[0]%2:arms.reverse()
                for arm in arms:
                    for rep in range(4):states.append(new(i,fam,key,j,e,ids,forced,arm,rep))
        active=states[:]
        for step in range(4):
            if not active:break
            groups={}
            if step:active.sort(key=lambda s:keyrank('round'+str(step),s.seed))
            for s in active:
                token=(s.i,s.key,s.arm) if step==0 else (s.i,s.key,s.arm,s.rep)
                groups.setdefault(token,[]).append(s)
            requests=[];pars=[]
            assert len(active)<=128
            for nreq,sts in enumerate(groups.values()):
                for obj in sts:obj.order=[nreq,len(groups)]
                s=sts[0]
                inp=g.req(s.ids,s.e.images) if s.arm=='free' else dict(prompt_token_ids=s.ids,multi_modal_data={'image':[s.e.images[0],s.e.images[-1]]})
                assert len(inp['multi_modal_data']['image'])==inp['prompt_token_ids'].count(151655)==2
                requests.append(inp)
                pars.append(SamplingParams(seed=s.seed+50*int(step>0)+step,n=len(sts),temperature=.7,top_p=1.,max_tokens=640,top_k=-1,detokenize=False,logit_bias={151655:-100.}))
            outs=eng.generate(requests,pars,use_tqdm=False)
            for sts,o,sp in zip(groups.values(),outs,pars,strict=True):
                assert len(sts)==len(o.outputs)
                for st,v in zip(sts,sorted(o.outputs,key=lambda w:w.index)):
                    apply(st,list(v.token_ids),v.finish_reason,sp.seed+v.index)
            active=[s for s in active if not s.end]
            print(mode,rank,bi,step,len(requests),len(active),round(time.monotonic()-tic,1),flush=True)
        assert not active
        for i,rid,fam,keys,jobs in block:
            res=[dict(key=s.key,arm=s.arm,rep=s.rep,trace=s.trace,end=s.end,base=s.base,boxes=s.e.boxes[s.base+1:]) for s in states if s.i==i]
            g.save(root/(rid+'.json'),dict(id=rid,keys=keys,res=res))
        print('batch',bi,len(states),sum(s.end=='answer' for s in states),flush=True)
if __name__=='__main__':
 stage=sys.argv[1]; mode1='prop' if stage=='actor' else 'read'
 sys.argv[1]=mode1
 engine=g.main()
 Path(mode1+'.done').write_text('0')
 sys.argv[1]=stage
 run(engine)
 Path(stage+'.done').write_text('0')

