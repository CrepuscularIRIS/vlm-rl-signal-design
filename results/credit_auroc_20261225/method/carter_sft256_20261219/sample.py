from common import *
from collections import Counter
def main():
 from vllm import LLM,SamplingParams
 tic=time.monotonic()
 data=panel();assert len(data)==256
 tries=Counter();valid=Counter()
 file=Path('draws.jsonl')
 if file.exists():
  for r in map(json.loads,file.open()):
   u=r['uid']; assert r['rep']==tries[u];tries[u]+=1;valid[u]+=int(r['valid'])
 engine=LLM(model=model,trust_remote_code=True,dtype='bfloat16',max_model_len=32768,tensor_parallel_size=1,gpu_memory_utilization=.75,max_num_batched_tokens=32768,max_num_seqs=128,limit_mm_per_prompt={'image':1},mm_processor_cache_gb=3,enable_prefix_caching=True,disable_log_stats=True,disable_custom_all_reduce=True,enforce_eager=True)
 try:
  with file.open('a') as out:
   for sweep in range(17):
    left=[r for r in data if valid[r['uid']]<8 and tries[r['uid']]<24]
    if not left:break
    for j in range(0,len(left),16):
     prompts=[];ps=[];tags=[]
     for row in left[j:j+16]:
      uid=row['uid'];r=request(row)
      assert dig(r['multi_modal_data']['image'][0].tobytes())==row['pixels']
      for rep in range(tries[uid],min(24,tries[uid]+8-valid[uid])):
       seed=int(dig(f'CARTER256-{uid}-{rep}'.encode())[:12],16)%(2**31-1)
       prompts.append(dict(prompt_token_ids=list(r['prompt_token_ids']),multi_modal_data=r['multi_modal_data']))
       ps.append(SamplingParams(n=1,seed=seed,temperature=.7,top_p=1.,top_k=-1,max_tokens=640-len(ins),detokenize=False,logit_bias={int(proc.image_token_id):-100}))
       tags.append((uid,rep,seed))
     outputs=engine.generate(prompts,ps,use_tqdm=False)
     for obj,(uid,rep,seed) in zip(outputs,tags,strict=True):
      o=obj.outputs[0];ids=ins+list(o.token_ids)
      txt=tok.decode(ids,skip_special_tokens=True).strip()
      y,legal,err=score_training(txt,pool[uid]['reward_model'],1,['original_image'],0,env.proto,compute_score,o.finish_reason)
      assert not y or legal
      out.write(json.dumps(dict(uid=uid,rep=rep,seed=seed,Y=int(y),valid=bool(legal),error=err,finish=o.finish_reason,text=txt,ids=ids))+'\n')
      tries[uid]+=1;valid[uid]+=int(legal)
     out.flush()
     print('progress',sweep,sum(tries.values()),sum(valid.values()),round(time.monotonic()-tic,1),flush=True)
  print('DONE',Counter(valid.values()),max(tries.values()))
 finally:engine.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
