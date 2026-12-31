"""Greedy immediate-answer probe, exact same natural history; independent grading only."""
import copy,hashlib,json,math,os,time
from pathlib import Path
from collections import Counter
from contextlib import contextmanager
from reward_caption import compute_score
from pbrs_qs import turn_spans,quiet_probe_reward
from caption_contracts import raw_image_prompt,validate_images

def sha(v):return hashlib.sha256(json.dumps(v,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def header(tok,step):
 text=f'<think>\nStep {step} | commit\n';ids=tok.encode(text,add_special_tokens=False);assert tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==text;return ids

def score(proc,proto,ids,finish,step,available,budget,target):
 text=proc.tokenizer.decode(ids,skip_special_tokens=True).strip()
 if finish=='length':return None,'length',text,None,[]
 try:p=proto.parse_step(text);errors=proto.check_step(p,expected_step=step,crops_used=len(available)-1,available=available,budget=budget)
 except (ValueError,KeyError,TypeError):return None,'parse_error',text,None,['parse_error']
 if errors or p.get('kind')!='answer':return None,'invalid',text,p.get('answer'),errors
 with quiet_probe_reward(): y=compute_score([{'response':text,'ground_truth':target}])[0]
 assert y in (0,1);return int(y),'answer',text,p.get('answer'),errors

def probe_batch(engine,proc,proto,jobs,limit_override=None,block=24):
 from vllm import SamplingParams
 records=[];begin=time.perf_counter();counts=Counter();tok=proc.tokenizer
 for start in range(0,len(jobs),block):
  req=[];params=[];meta=[]
  for j in jobs[start:start+block]:
   ids=j['ids'];gr=j['grid'];imgs=j['images'];head=header(tok,j['step']);validate_images(ids,gr,proc);assert len(imgs)==len(gr)==len(j['available']);assert len(imgs)-1==j['step']-1
   cap=min(640-len(head),j['cap']-len(ids)-len(head));cap=min(cap,limit_override) if limit_override else cap
   base={k:j[k] for k in ('key','qid','step','available','budget')};base.update(prefix_sha256=sha(ids),grid=gr,view_count=len(imgs),prefix_tokens=len(ids),head_ids=head,remaining_crops=j['budget']-len(imgs)+1,cap=cap,view_sizes=[list(im.size) for im in imgs])
   if cap<1:records.append(dict(**base,S=None,status='context_limit',sampled_ids=[],finish=None));counts['context_limit']+=1;continue
   raw=raw_image_prompt(ids,gr,proc);req.append(dict(prompt_token_ids=raw+head,multi_modal_data={'image':imgs}));sd=int(hashlib.sha256(j['key'].encode()).hexdigest()[:8],16)%2**31
   params.append(SamplingParams(n=1,temperature=0.,top_p=1.,top_k=-1,max_tokens=cap,seed=sd,detokenize=False,logit_bias={int(proc.image_token_id):-100}));meta.append((j,base,head,sd))
  if not req:continue
  t=time.perf_counter();out=engine.generate(req,params,use_tqdm=False);elapsed=time.perf_counter()-t;counts['engine_calls']+=1
  for o,(j,b,head,sd) in zip(out,meta,strict=True):
   assert list(o.prompt_token_ids)==list(j['ids'])+head and len(o.outputs)==1;res=o.outputs[0];sample=list(res.token_ids);assert len(sample)<=b['cap'];S,status,text,answer,err=score(proc,proto,head+sample,res.finish_reason,j['step'],j['available'],j['budget'],j['target']);records.append(dict(**b,S=S,status=status,text=text,answer=answer,errors=err,sampled_ids=sample,finish=res.finish_reason,seed=sd,actual_prompt_sha256=sha(o.prompt_token_ids),batch_seconds_share=elapsed/len(req)));counts[status]+=1;counts['generated_tokens']+=len(sample);counts['processed_tokens']+=len(j['ids'])+len(head)+len(sample)
 return records,dict(seconds=time.perf_counter()-begin,requests=len(jobs),counts=dict(counts))

def post_rollout(engine,proc,proto,states,source_mm,n,mask_truncated,mask_overturn,rank,call):
 from easyr1_caption import exclude_trajectory
 valid=[];ys=[];spans=[];labels=[];behaviors=[]
 with quiet_probe_reward():
  inputs=[]
  for i,s in enumerate(states):
   skip=exclude_trajectory(s['terminal'],s.get('last_round_grounding',False),mask_truncated,mask_overturn);sp=turn_spans(s['segments']);spans.append(sp);valid.append(not skip and any(e>a for a,e,t in sp));label=source_mm[i]['env']['shadow_target'];labels.append(label);behaviors.append([proto.parse_step(proc.tokenizer.decode(ids,skip_special_tokens=True)).get('behavior','unknown') for ids,flag in s['segments'] if flag])
   text=proc.tokenizer.decode([t for ids,flag in s['segments'] if flag for t in ids],skip_special_tokens=True) if not skip and s['terminal']=='answer' else '';inputs.append(dict(response=text,ground_truth=label))
  ys=[int(x) for x in compute_score(inputs)]
 jobs=[];values=[[0]+[None]*(len(sp)-1) if sp else [] for sp in spans];mixed=0
 for off in range(0,len(states),n):
  members=[i for i in range(off,off+n) if valid[i]]
  if len({ys[i] for i in members})<2:continue
  mixed+=1
  for i in members:
   s=states[i];qid=source_mm[i]['env']['qid']
   for a,b,t in spans[i]:
    if t==0 or a==b:continue
    end=s['initial_length']+a;gr=s['grid'][:t+1];imgs=s['images'][:t+1];assert len(gr)==len(imgs)==t+1
    jobs.append(dict(key=f'{rank}:{call}:{i}:{t}',qid=qid,step=t+1,ids=s['ids'][:end],grid=gr,images=imgs,available=s['env'].available[:t+1],budget=5,cap=s['cap'],target=labels[i]))
 records,timing=probe_batch(engine,proc,proto,jobs,block=int(os.getenv('SHADOW_PROBE_BLOCK','24')))
 for r in records:
  i,t=map(int,r['key'].split(':')[-2:]);values[i][t]=r['S'];r['Y']=ys[i];r['rank']=rank;r['call']=call
 # Persist actual scored outputs and compact context fingerprint; no gold text in engine inputs.
 D=Path(os.environ['SHADOW_EVIDENCE']);fp=D/f'probe_rank{rank}.jsonl'
 with fp.open('a') as f:
  for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 with (D/f'timing_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(dict(call=call,mixed_groups=mixed,raw_groups=len(states)//n,**timing))+'\n')
 return [dict(S=v,spans=sp,Y=y,valid=ok,source=source_mm[i]['env']['qid'].split(':')[1],behavior=behaviors[i]) for i,(v,sp,y,ok) in enumerate(zip(values,spans,ys,valid))],timing
