import json,sys,hashlib,time,os,copy
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor
arm,phase=sys.argv[1:3]
root=Path('PROJECT_ROOT/outputs')
ck=root/{
 'SFT':'sft_fv2beh4kch_q3vl4b',
 'NS8':'grpo_fv1_neutral_sg_q4b_20261219_v2/ckpt/global_step_8/actor/huggingface',
 'SG51':'grpo_fv1_signed_gold_q4b_20261218_v1/ckpt/global_step_51/actor/huggingface'}[arm]
prompts={'raw':'','check':'\nCheck each earlier claim against the latest image. Correct contradictions and keep facts that are still supported.',
 'general':'\nConsider the original question and the available information carefully. Please provide your answer in the requested format.'}
def hashb(x):return hashlib.sha256(x).hexdigest()
def tid(x):return hashb(json.dumps(x).encode())
def panel(p):
 for x in json.load(open('panel.json')):
  ims=[];sha=[]
  for z in x['content']:
   if z['type']=='image':
    f=Path(z['file']); assert hashb(f.read_bytes())==z['sha256']
    ims.append(Image.open(f).convert('RGB'));sha.append(z['sha256'])
  assert len(ims)==3 and (sha[1]==sha[2])==(x['level']=='low')
  for key,addon in prompts.items():
   cc=[{'type':'image'} if c['type']=='image' else c for c in x['content']]
   if addon:cc.append(dict(type='text',text=addon))
   txt=p.apply_chat_template([dict(role='system',content=x['system']),dict(role='user',content=cc)],tokenize=False,add_generation_prompt=True)
   ids=p.tokenizer.encode(txt,add_special_tokens=False)
   assert ids.count(p.image_token_id)==3
   if not addon: base=len(ids)
   assert len(ids)-base==(20 if addon else 0)
   yield dict(prompt_token_ids=ids,multi_modal_data={'image':ims}),dict(uid=x['uid'],arm=x['arm'],level=x['level'],mode=key,imgs=sha,ids=tid(ids),nt=len(ids)),None
def natural(p):
 import frozen_run as fr
 ref=json.load(open('ref.json'))
 for a in fr.rows:
  gen=fr.inputs(a,p,phase=='pf')
  for ix in range(2):
   req,ch,ins=next(gen)
   assert ch in ref
   ids=req['prompt_token_ids'];pos=len(ids)-len(ins)-1-ids[:-len(ins)][::-1].index(p.tokenizer.convert_tokens_to_ids('<|im_end|>'))
   assert p.tokenizer.decode(ids[pos:-len(ins)])=='<|im_end|>\n<|im_start|>assistant\n'
   for mode,addon in (prompts.items() if ix==0 else [('neutral','')]):
    newids=ids[:pos]+p.tokenizer.encode(addon,add_special_tokens=False)+ids[pos:]
    assert len(newids)==len(ids)+(20 if addon else 0)
    yield dict(req,prompt_token_ids=newids),dict(uid=ch['uid'],arm='real',level='fixed',mode=mode,imgs=ch['pixel'],ids=tid(newids),nt=len(newids)),(a,ins)
def main():
 t=time.monotonic()
 p=AutoProcessor.from_pretrained(str(ck),local_files_only=True,trust_remote_code=True)
 fs=[('panel',panel,5,30)]
 if arm=='SG51':fs.append(('real',natural,4,16))
 if phase=='pf':
  print(ck)
  for label,fn,n,b in fs:
   checks=[ch for req,ch,v in fn(p)]
   assert len(checks)==(198 if label=='panel' else 128)
   Path(arm+label+'.pf').write_text(json.dumps(checks))
   print('verified',label,len(checks))
  return
 from vllm import LLM,SamplingParams
 engine=LLM(model=str(ck),dtype='bfloat16',trust_remote_code=True,max_model_len=32768,tensor_parallel_size=1,gpu_memory_utilization=.72,enable_prefix_caching=True,max_num_seqs=32,max_num_batched_tokens=16384,limit_mm_per_prompt={'image':18},mm_processor_cache_gb=0,seed=20261219,disable_log_stats=True,disable_custom_all_reduce=True)
 print('LOAD',time.monotonic()-t)
 for label,fn,n,b in fs:
  checks=json.load(open(arm+label+'.pf')); start=time.monotonic();count=0
  with open(arm+label+'.jsonl','x') as f:
   batch=[]
   for idx,(req,ch,extra) in enumerate(fn(p)):
    assert ch==checks[idx]
    for rep in range(n):
     temp=.7 if rep<4 else 0
     seed=int(hashb(('f4|20261219|'+ch['uid']+'|'+str(rep)).encode())[:7],16)
     param=SamplingParams(n=1,seed=seed,temperature=temp,top_p=1.,top_k=-1,max_tokens=(640-len(extra[1]) if extra else 192),detokenize=False,logit_bias={int(p.image_token_id):-100})
     batch.append((req,param,dict(ch,rep=rep,temp=temp,seed=seed),extra))
    if len(batch)<b and idx<len(checks)-1:continue
    zs=engine.generate([v[0] for v in batch],[v[1] for v in batch],use_tqdm=False)
    for (rq,sp,r,ex),z in zip(batch,zs,strict=True):
     v=z.outputs[0]; ins=ex[1] if ex else []
     text=p.tokenizer.decode(ins+list(v.token_ids),skip_special_tokens=False).replace('<|im_end|>','').replace('<|endoftext|>','').strip()
     m=rq['multi_modal_data']['image']
     assert z.prompt_token_ids.count(p.image_token_id)>=len(m)
     r.update(finish=v.finish_reason,raw=text,nin=len(z.prompt_token_ids),nout=len(v.token_ids),cached=getattr(z,'num_cached_tokens',None),nvis=z.prompt_token_ids.count(p.image_token_id))
     if ex:
      import frozen_run as fr
      a=ex[0];d=len(a['t']);q=fr.proto.parse_step(text)
      err=fr.proto.check_step(q,expected_step=d+1,crops_used=d,available=['original_image']+['observation_'+str(k+1) for k in range(d)],budget=d)
      valid=v.finish_reason!='length' and not err and q.get('kind')=='answer'
      pred=fr.score(text,a['case'])['strict']
      r.update(y=int(valid and pred['correct']),legal=valid,ans=pred['answer'],errors=err)
     f.write(json.dumps(r,ensure_ascii=False)+'\n')
    f.flush();count+=len(batch);batch=[]
    print('progress',arm,label,count,round(time.monotonic()-start,3))
   assert count==len(checks)*n
if __name__=='__main__':main()
