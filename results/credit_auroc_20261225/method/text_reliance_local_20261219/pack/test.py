from protocol import *
from PIL import Image
import sys,time
from transformers import AutoProcessor
arm,phase=sys.argv[1:]
ck=Path('PROJECT_ROOT/outputs')/dict(SFT='sft_fv2beh4kch_q3vl4b',A51='grpo_fv1_sc_ab_20261204T164351Z_A/ckpt/global_step_51/actor/huggingface',B51='grpo_fv1_sc_ab_20261204T164351Z_B/ckpt/global_step_51/actor/huggingface',SG51='grpo_fv1_signed_gold_q4b_20261218_v1/ckpt/global_step_51/actor/huggingface')[arm]
def main():
 p=AutoProcessor.from_pretrained(str(ck),local_files_only=True,trust_remote_code=True)
 xs=data();jobs=[];meta=[]
 for r in xs:
  ims=[Image.open(v['file']).convert('RGB') for v in r['pics']]
  for k in modes:
   cc=[dict(type='text',text=v) if isinstance(v,str) else dict(type='image') for v in msg(r,k)]
   txt=p.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=cc)],tokenize=False,add_generation_prompt=True)
   ids=p.tokenizer.encode(txt,add_special_tokens=False)
   assert ids.count(p.image_token_id)==2
   if k=='orig':prev=ids
   elif k!='neutral':assert len(ids)==len(prev) and sum(i!=j for i,j in zip(ids,prev))==1,(r['id'],k)
   meta.append(dict(id=r['id'],mode=k,sig=signature(r,k),ids=sha(json.dumps(ids).encode()),n=len(ids)))
   jobs.append(dict(prompt_token_ids=ids,multi_modal_data={'image':ims}))
 ref=Path(arm+'.pf')
 if phase=='pf':
  ref.write_text(json.dumps(meta));print('verified',len(jobs),ck);return
 assert json.load(ref.open())==meta
 from vllm import LLM,SamplingParams
 llm=LLM(model=str(ck),max_model_len=8192,tensor_parallel_size=1,dtype='bfloat16',enable_prefix_caching=True,limit_mm_per_prompt={'image':2},gpu_memory_utilization=.50,max_num_seqs=32,max_num_batched_tokens=8192,seed=20261219,disable_log_stats=True,disable_custom_all_reduce=True)
 start=time.monotonic()
 with open(arm+'.jsonl','x') as f:
  for j in range(0,len(jobs),6):
   batch=[];sp=[];details=[]
   for r,x in zip(meta[j:j+6],jobs[j:j+6]):
    for i in range(5):
     seed=20261219+r['id']*10+i
     sp.append(SamplingParams(temperature=0 if i==0 else .7,seed=seed,top_k=-1,top_p=1.,max_tokens=192))
     batch.append(x);details.append(dict(r,rep=i,seed=seed))
   for m,z in zip(details,llm.generate(batch,sp,use_tqdm=False),strict=True):
    v=z.outputs[0];vis=z.prompt_token_ids.count(p.image_token_id);assert vis>2
    print(json.dumps(dict(m,model=arm,raw=v.text,finish_reason=v.finish_reason,vis=vis,nout=len(v.token_ids))),file=f)
   f.flush();print('DONE',j,time.monotonic()-start)
if __name__=='__main__':main()
