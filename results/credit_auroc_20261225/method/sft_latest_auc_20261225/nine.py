from pathlib import Path
import sys,os,hashlib,time,copy,json,itertools
from types import SimpleNamespace as NS
from harness import start,prepare,advance,stable_seed,MAX_LEN
from heads import templates,make
from cls12_answers import score
from present import proto
from transformers import AutoProcessor
D=Path(__file__).resolve().parent
H=lambda x:hashlib.sha256(x).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
def save(p,r):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def outpath(i,n):return D/n/(str(i).zfill(3)+'.json')
def getproc():
 return AutoProcessor.from_pretrained(os.environ['SFT'],local_files_only=True)
def clone(st):
 t=copy.copy(st);t.msgs=copy.deepcopy(st.msgs);t.images=list(st.images);t.turns=copy.deepcopy(st.turns);t.env=copy.copy(st.env)
 for k in ['images','available','boxes']:setattr(t.env,k,list(getattr(st.env,k)))
 return t
def submit(st,proc):
 _,req,n,keep=prepare(st,proc,'latest')
 b=len(st.case['images']);k=st.env.crops
 assert list(keep)==list(range(b))+([b+k-1] if k else [])
 return req,n,list(keep)
def pack(s):
 c=s.case;last=s.turns[-1]['text'] if s.turns else ''
 clean=s.end=='answer' and all(not t['check_errors'] for t in s.turns)
 y=score(last if clean else '',c)['strict']['correct']
 return dict(rep=s.sample,Y=int(y and clean),end=s.end,clean=clean,n=s.env.crops,boxes=s.env.boxes[1:],turns=[dict(ids=t['ids'],finish=t['finish'],nt=t['nt'],keep=t['keep'],seed=t['seed']) for t in s.turns])
def restore(c,r,p):
 st=start(c)
 yield st
 for k,t in enumerate(r['turns'][:r['n']]):
    advance(st,NS(token_ids=t['ids'],finish_reason=t['finish']),p)
    assert st.env.crops==k+1 and not st.end and list(st.env.boxes[-1])==r['boxes'][k]
    yield st
def validate(i,c,p):
 s=start(c);req,n,keep=submit(s,p)
 assert req['prompt_token_ids'].count(p.image_token_id)==len(c['images'])
 m=list(make(p.tokenizer,0,c,{'G0':templates(0)['G0']}))
 assert len(m) in (1,2) and all(len(a['ids'])>1 for a in m) and sum('mc' in a or 'short' in a for a in m)==1,(i,m)
 return dict(i=i,n=n,uid=c['uid'],images=len(keep),families=[H(Path(f).read_bytes()) for f in c['images']],prompt=H(json.dumps(req['prompt_token_ids']).encode()))
def run(rank,mode):
 from vllm import LLM,SamplingParams
 p=getproc();starttime=time.time()
 z=list(enumerate(J(D/'nine.json')))[rank::4]
 if mode=='pre':
    pp=[validate(i,c,p) for i,c in z]
    save(D/('pre'+str(rank)+'.json'),pp);print(len(pp),max(x['n'] for x in pp));return
 pf={v['i']:v for v in J(D/('pre'+str(rank)+'.json'))}
 assert len(pf)==108
 engine=LLM(model=os.environ['SFT'],trust_remote_code=True,dtype='bfloat16',max_model_len=32768,tensor_parallel_size=1,gpu_memory_utilization=.78,max_num_batched_tokens=16384,max_num_seqs=80,limit_mm_per_prompt={'image':10},mm_processor_cache_gb=4,enable_prefix_caching=True,disable_log_stats=True,disable_custom_all_reduce=True,seed=20261225)
 def gen(batch):
    pars=[SamplingParams(n=1,seed=v[2],temperature=.7,top_p=1.,top_k=-1,max_tokens=v[1],detokenize=False,logit_bias={int(p.image_token_id):-100}) for v in batch]
    for (req,m,seed),r in zip(batch,engine.generate([v[0] for v in batch],pars,use_tqdm=False),strict=True):
        yield r.outputs[0],len(r.prompt_token_ids)
 for off in range(0,len(z),8):
    b=[(i,c) for i,c in z[off:off+8] if not outpath(i,'episodes').exists()]
    if not b:continue
    ss=[]
    for i,c in b:
        assert validate(i,c,p)==pf[i]
        base=start(c)
        for rep in range(8):
            s=clone(base);s.sample=rep;ss.append(s)
    for step in range(6):
        batch=[];info=[]
        for st in ss:
            if st.end:continue
            req,n,keep=submit(st,p);cap=min(640,MAX_LEN-n)
            if cap<=0:st.end='overlong';continue
            seed=stable_seed(20261225,st.case['uid'],st.sample,step)
            batch.append((req,cap,seed));info.append((st,n,keep,seed))
        if not batch:break
        for (st,n,keep,seed),(o,nt) in zip(info,gen(batch),strict=True):
            assert n==nt
            advance(st,o,p)
            st.turns[-1].update(keep=keep,nt=n,ids=list(o.token_ids),seed=seed)
    assert all(s.end for s in ss)
    for (i,c),j in zip(b,range(0,len(ss),8)):
        rows=[pack(s) for s in ss[j:j+8]]
        assert len(rows)==8 and all(t.case['uid']==c['uid'] for t in ss[j:j+8])
        save(outpath(i,'episodes'),dict(**pf[i],rows=rows))
    print('episodes',rank,off,len(ss),sum(s.end=='answer' for s in ss),round(time.time()-starttime,1),flush=True)
 if mode=='episodes':return
 for off in range(0,len(z),5):
    b=[(i,c) for i,c in z[off:off+5] if not outpath(i,'forced').exists()]
    if not b:continue
    batch=[];info=[];out={i:[] for i,c in b}
    for i,c in b:
        r=J(outpath(i,'episodes'))
        for tr in r['rows'][:2]:
            for k,s in enumerate(restore(c,tr,p)):
                if k==0 and tr['rep']==1:continue
                req,n,keep=submit(s,p)
                head=p.tokenizer.encode(f'<think>\nStep {k+1} | commit\n',add_special_tokens=False)
                req['prompt_token_ids']+=head
                cap=min(640,MAX_LEN-n)-len(head)
                if cap<1:continue
                for j in range(4):
                    seed=stable_seed(20261226,c['uid'],tr['rep']*4+j,k)
                    batch.append((req,cap,seed));info.append((i,c,tr['rep'],k,j,seed,head,n,keep))
    for (i,c,rep,k,j,seed,head,n,keep),(o,nt) in zip(info,gen(batch),strict=True):
        assert n+len(head)==nt
        t=p.tokenizer.decode(head+list(o.token_ids),skip_special_tokens=True).strip()
        q=proto.parse_step(t);ok=o.finish_reason!='length' and q.get('kind')=='answer' and not proto.check_step(q,expected_step=k+1,crops_used=k,available=['original_image']+['observation_'+str(z+1)for z in range(k)],budget=5)
        y=int(ok and score(t,c)['strict']['correct'])
        out[i].append(dict(rep=rep,k=k,j=j,seed=seed,nt=n,keep=keep,valid=ok,y=y,txt=t))
    for i,c in b:save(outpath(i,'forced'),out[i])
    print('forced',rank,off,len(batch),sum(v['valid'] for l in out.values() for v in l),round(time.time()-starttime,1),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
