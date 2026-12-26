from nine import *
from present import present
import random
def controls(s,i):
 # Each draw keeps crop size and the text/geometry in the tool registry.
 e=s.env;x,y,a,b=e.boxes[-1];w=a-x;h=b-y
 r=random.Random(32707+i);pairs=[];seen=set()
 def check(X,Y):
    if (X,Y)==(x,y) or (X,Y) in seen:return
    seen.add((X,Y))
    share=max(0,w-abs(X-x))*max(0,h-abs(Y-y))/(w*h)
    im=present(e.full.crop((X,Y,X+w,Y+h)))
    assert im.size==s.images[-1].size
    if im.tobytes()!=s.images[-1].tobytes():pairs.append((share,(X,Y,X+w,Y+h),im))
 # Prefer low overlap, random candidates from valid locations; no reference box.
 for j in range(32):
    X=r.randint(0,e.W-w);Y=r.randint(0,e.H-h)
    if max(0,w-abs(X-x))*max(0,h-abs(Y-y))<=.25*w*h:check(X,Y)
    if len(pairs)==4:break
 if len(pairs)<4:
    for X in [0,e.W-w]:
        for Y in [0,e.H-h]:check(X,Y)
 return sorted(pairs,key=lambda a:a[0])[:4]
def panel(i,c,p):
 rec=J(outpath(i,'episodes'))
 # Earliest sampled trajectory to reach second crop. Fall back to first crop.
 for k in [2,1]:
    for tr in rec['rows']:
        if tr['n']<k:continue
        s=next(itertools.islice(restore(c,tr,p),k,k+1))
        a=controls(s,i)
        if len(a)==4:return s,tr,k,a
 return None
def run(rank):
 from vllm import LLM,SamplingParams
 p=getproc();tic=time.time()
 z=list(enumerate(J('nine.json')))[rank::4]
 engine=LLM(model=os.environ['SFT'],trust_remote_code=True,dtype='bfloat16',max_model_len=32768,tensor_parallel_size=1,gpu_memory_utilization=.78,max_num_batched_tokens=16384,max_num_seqs=80,limit_mm_per_prompt={'image':10},mm_processor_cache_gb=4,enable_prefix_caching=True,disable_log_stats=True,disable_custom_all_reduce=True,seed=20261225)
 for off in range(0,len(z),8):
    tasks=[];out={}
    for i,c in z[off:off+8]:
        if outpath(i,'forks').exists():continue
        q=panel(i,c,p)
        if not q:
            save(outpath(i,'forks'),dict(i=i,rows=[]));continue
        s,tr,k,a=q;out[i]=dict(i=i,k=k,rep=tr['rep'],ctrl=[(d,b) for d,b,im in a],rows=[])
        for kind in ['real','swap']:
            for j,(_,_,im) in enumerate(a):
                t=clone(s);t.sample=j
                tasks.append((i,t,kind,j,k,None if kind=='real' else im))
    for step in range(5):
        batch=[];meta=[];params=[]
        for i,t,kind,j,k,im in tasks:
            if t.end:continue
            assert len(t.turns)==k+step
            req,n,keep=submit(t,p)
            if step==0 and im is not None:req['multi_modal_data']['image']=req['multi_modal_data']['image'][:-1]+[im]
            cap=min(640,MAX_LEN-n)
            assert cap>0
            # Same per-step seed for paired proposals.
            seed=stable_seed(20261227,t.case['uid'],j,k+step)
            batch.append(req);meta.append((t,n,keep,seed))
            params.append(SamplingParams(n=1,seed=seed,temperature=.7,top_p=1.,top_k=-1,max_tokens=cap,detokenize=False,logit_bias={int(p.image_token_id):-100}))
        if not batch:break
        for (t,n,keep,seed),v in zip(meta,engine.generate(batch,params,use_tqdm=False),strict=True):
            assert len(v.prompt_token_ids)==n
            o=v.outputs[0];advance(t,o,p)
            t.turns[-1].update(keep=keep,nt=n,ids=list(o.token_ids),seed=seed)
    for i,t,kind,j,k,im in tasks:
        assert t.end
        t.turns=t.turns[k:]
        out[i]['rows'].append(dict(**pack(t),kind=kind,first=t.turns[0]['parsed'].get('kind')))
    for i,d in out.items():
        assert len(d['rows'])==8
        save(outpath(i,'forks'),d)
    print('forks',rank,off,len(tasks),round(time.time()-tic,1),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
