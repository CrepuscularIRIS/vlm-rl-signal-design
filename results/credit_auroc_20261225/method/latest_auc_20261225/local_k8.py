"""Cloud unified four-model exact-history F4/K8, no training."""
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
import history
D0=Path(__file__).resolve().parent
D=D0.parents[1]/'ideaspark_run/condition-continue-credit/c2c_router_stage2_20261206'
F=D.parent/'behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204'
sys.path.insert(0,str(F/'runtime'))
import run_oracles as R
from code_grpo.forced_answer import caption_zero_tail,prefix
from code_grpo.reward_caption import compute_score
from transformers import AutoProcessor
from vllm import LLM,SamplingParams
TURN=640;TOTAL=8192;CONTEXT=32768;BUDGET=5
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pix(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def clone(st):
 x=copy.copy(st);x.msgs=copy.deepcopy(st.msgs);x.images=list(st.images);x.turns=copy.deepcopy(st.turns)
 x.env=copy.copy(st.env);x.env.boxes=list(st.env.boxes);x.env.images=list(st.env.images);x.env.available=list(st.env.available)
 return x
def ph(st,proc):
 _,req,_,grid=R.render_fast(st,proc)
 return hashlib.sha256(json.dumps(dict(ids=req['prompt_token_ids'],grid=grid,pixel=[pix(z) for z in st.images]),sort_keys=True).encode()).hexdigest()
def score(case,txt):
 y=int(compute_score([dict(response=txt,ground_truth=dict(group='G2' if case['answer_kind']=='mcq' else 'G4',ground_truth=case['answer'],question=case['question']))])[0])
 y2=int(R.score(txt,case)['strict']['correct'])
 assert y==y2,(case['uid'],y,y2,txt)
 return y
def zero(st):
 z=clone(st);z.msgs[-1]['content'][-1]['text']=caption_zero_tail(z.msgs[-1]['content'][-1]['text'],R.proto);return z
def run():
 p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--model',required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--limit',type=int,default=152);a=p.parse_args()
 panel=json.load(open(F/'panel.json'));assert len(panel)==152
 assets=json.load(open(D/'LOCAL_ASSETS.json'));assert len(assets)==152
 assert sha(F/'panel.json')==json.load(open(F/'panel_receipt.json'))['sha']
 out=D0/'results';out.mkdir(exist_ok=True)
 proc=AutoProcessor.from_pretrained(a.model,local_files_only=True,trust_remote_code=True)
 def bases(c):
  x=dict(case=dict(c['case'],images=[assets[c['uid']]]),trajectory=c['trajectory'])
  assert sha(assets[c['uid']])==c['sha']
  h=R.replay(x,proc,1,clean=False,stop=False);h.initial_prompt=c['trajectory']['initial_prompt'];h0=R.make_initial(x)
  assert proc.apply_chat_template(h0.msgs,add_generation_prompt=True,tokenize=False)==c['trajectory']['initial_prompt']
  assert [list(z.size) for z in h.images]==c['trajectory']['presented_images']
  assert h0.images[0].tobytes()==h.images[0].tobytes()
  return {'K':h,'F':zero(h),'F0':zero(h0)}
 pfpath=D/'results'/(a.tag+'_preflight.json')
 if a.preflight:
  rr=[]
  for c in panel:
   for arm,st in [('K',bases(c)['K'])]:
    _,fast,n,g=R.render_fast(st,proc);_,slow,nn,gg=R.render(st,proc)
    assert fast['prompt_token_ids']==slow['prompt_token_ids'] and n==nn and g==gg,(c['uid'],arm)
    rr.append(dict(uid=c['uid'],arm=arm,prefix=ph(st,proc),pixels=[pix(z) for z in st.images],grid=g,prompt_tokens=n))
  pfpath.write_text(json.dumps(rr,indent=2)+'\n');print('PREFLIGHT',len(rr),flush=True);return
 pf={(r['uid'],r['arm']):r for r in json.load(open(pfpath))};assert len(pf)==152
 old={(r['uid'],r['arm']):r for r in json.load(open(F/'results/MaskOff_preflight.json')) if r['arm']=='K'}
 assert pf==old
 assert 1<=a.limit<=152
 panel=panel[:a.limit]
 path=out/(a.tag+'.jsonl');done={(r['uid'],r['arm'],r['rep']) for r in map(json.loads,path.open())} if path.exists() else set()
 t=time.monotonic()
 engine=LLM(model=a.model,trust_remote_code=True,dtype='bfloat16',max_model_len=CONTEXT,tensor_parallel_size=1,gpu_memory_utilization=.72,max_num_batched_tokens=16384,max_num_seqs=64,limit_mm_per_prompt={'image':6,'video':0},mm_processor_cache_gb=4,enable_prefix_caching=True,disable_log_stats=True,disable_custom_all_reduce=True)
 def first(c,arm,k,st):
  h=ph(st,proc);assert h==pf[c['uid'],arm]['prefix']
  return dict(c=c,arm=arm,rep=k,st=clone(st),prefix=h,natural_prefix=pf[c['uid'],'K']['prefix'],prior=len(st.turns))
 def call(jobs,forced=False):
  if not jobs:return []
  req=[];params=[];meta=[]
  for j in jobs:
   st=j['st'];req_st,keep=history.project(st,'latest')
   _,r,plen,_=R.render_fast(req_st,proc)
   assert len(req_st.images)==r['prompt_token_ids'].count(151655)==2
   j.setdefault('visibility',[]).append([list(keep),plen])
   ins=proc.tokenizer.encode(prefix(len(st.turns)+1,'commit')+'\n',add_special_tokens=False) if forced else []
   r['prompt_token_ids']+=ins
   seed=R.stable_seed(20261204,j['c']['uid']+':'+j['arm']+(':retry' if forced else ''),j['rep'],len(st.turns))
   m=min(TURN-len(ins),TOTAL-st.gen_tokens-len(ins),CONTEXT-plen-len(ins));assert m>0
   req.append(r);params.append(SamplingParams(n=1,seed=seed,temperature=.7,top_p=1.,top_k=-1,max_tokens=m,detokenize=False,logit_bias={int(proc.image_token_id):-100}));meta.append((ins,seed))
  oo=engine.generate(req,params,use_tqdm=False);assert len(oo)==len(jobs)
  result=[]
  for j,m,o in zip(jobs,meta,oo):
   st=j['st'];v=o.outputs[0];tok=m[0]+list(v.token_ids)
   txt=proc.tokenizer.decode(tok,skip_special_tokens=False).replace('<|im_end|>','').replace('<|endoftext|>','').strip()
   pp=R.proto.parse_step(txt);err=R.proto.check_step(pp,expected_step=len(st.turns)+1,crops_used=st.env.crops,available=st.env.available,budget=BUDGET if j['arm']=='K' else st.env.crops)
   valid=v.finish_reason!='length' and not err and pp.get('kind')=='answer'
   result.append(dict(text=txt,parsed=pp,check_errors=err,finish=v.finish_reason,valid=valid,seed=m[1],generated_tokens=len(v.token_ids),prefill_tokens=len(m[0]),crop_request=pp.get('kind')=='grounding',token_ids=tok))
  return result
 def base_output(j):
  c=j['c'];return dict(visibility=j['visibility'],uid=c['uid'],benchmark=c['benchmark'],selection=c['selection'],arm=j['arm'],rep=j['rep'],prefix=j['prefix'],natural_prefix=j['natural_prefix'])
 def direct(jobs,f):
  rr=call(jobs);indexes=[i for i,r in enumerate(rr) if not r['valid'] and r['crop_request']]
  retry=dict(zip(indexes,call([jobs[i] for i in indexes],True)))
  for i,(j,r) in enumerate(zip(jobs,rr)):
   r['Y']=score(j['st'].case,r['text'] if r['valid'] else '')
   q=retry.get(i)
   if q:q['Y']=score(j['st'].case,q['text'] if q['valid'] else '')
   z=q or r;f.write(json.dumps(dict(**base_output(j),original_attempt=r,prefill_retry=q,Y=z['Y'],legal=z['valid'],new_crops=0),ensure_ascii=False)+'\n')
 def natural(jobs,f):
  active=jobs
  while active:
   rr=call(active);again=[]
   for j,r in zip(active,rr):
    st=j['st'];pp=r['parsed'];err=r['check_errors']
    if r['finish']=='length' or err or pp.get('kind') not in ('grounding','answer'):
     st.gen_tokens+=len(r['token_ids']);st.turns.append(dict(text=r['text'],finish=r['finish'],parsed=pp,check_errors=err))
     st.end='length' if r['finish']=='length' else 'invalid'
    else:R.finish_turn(st,NS(token_ids=r['token_ids'],finish_reason=r['finish']),proc.tokenizer,BUDGET)
    st.turns[-1]['sampled_token_ids']=r['token_ids']
    if st.end is None and len(st.turns)>=6:st.end='no_answer'
    if st.end is None:again.append(j);continue
    turns=st.turns[j['prior']:];txt=turns[-1]['text'] if st.end=='answer' else ''
    f.write(json.dumps(dict(**base_output(j),Y=score(st.case,txt),terminal=st.end,legal=st.end=='answer',new_crops=st.env.crops-1,generated_tokens=st.gen_tokens,
       turns=turns,boxes=[list(z) for z in st.env.boxes[1:]],presented_images=[list(z.size) for z in st.images]),ensure_ascii=False)+'\n')
   active=again
 with path.open('a',buffering=1) as f:
  for arm in ('K',):
   n=8 if arm=='K' else 4
   for i in range(0,len(panel),8):
    jobs=[]
    for c in panel[i:i+8]:
     b=bases(c)[arm]
     jobs.extend(first(c,arm,k,b) for k in range(n) if (c['uid'],arm,k) not in done)
    if jobs:(natural if arm=='K' else direct)(jobs,f)
    print('PROGRESS',arm,min(i+8,len(panel)),'/',len(panel),'sec',round(time.monotonic()-t),flush=True)
 rows=list(map(json.loads,path.open()));keys={(r['uid'],r['arm'],r['rep']) for r in rows}
 expected={(c['uid'],arm,k) for c in panel for arm in ('K',) for k in range(8)}
 assert len(rows)==len(keys)==len(expected)==8*len(panel) and keys==expected
 (out/(a.tag+'_receipt.json')).write_text(json.dumps({'tag':a.tag,'model':a.model,'rows':len(rows),'wall_seconds':time.monotonic()-t,'panel_sha':sha(F/'panel.json'),'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'strict_double_score':True,'prefix_match':True},indent=2)+'\n')
if __name__=='__main__':run()
