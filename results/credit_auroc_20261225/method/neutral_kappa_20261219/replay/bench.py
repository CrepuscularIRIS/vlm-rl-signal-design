import os,sys,time,pickle,json,math
from pathlib import Path
from collections import Counter
from neutral import rewrite,collapse
def main():
 import torch
 import easyr1_caption as cap
 from fw_rollout import plan,fill
 import body_reader
 from joint_credit import score_batch
 from caption_contracts import raw_image_prompt
 from depth_body import suffix
 from vllm import LLM,SamplingParams
 from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
 from verl.utils.dataset import process_image
 model=os.environ['MODEL']
 assert torch.cuda.device_count()==1
 proc=AutoProcessor.from_pretrained(model,local_files_only=True)
 tok=proc.tokenizer
 engine=LLM(model=model,trust_remote_code=True,dtype='bfloat16',max_model_len=32768,tensor_parallel_size=1,gpu_memory_utilization=.6,max_num_batched_tokens=16384,limit_mm_per_prompt={'image':10},mm_processor_cache_gb=4,enable_prefix_caching=True,disable_log_stats=False,disable_custom_all_reduce=True,enable_chunked_prefill=True,seed=1,enforce_eager=False)
 try:
  body_reader._MODEL=Qwen3VLForConditionalGeneration.from_pretrained(model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval().requires_grad_(False).cuda()
  assert not any(x.requires_grad for x in body_reader._MODEL.parameters())
  def run(rank):
   with open(f'pack{rank}.pkl','rb') as f:states,mm,refs,hist=pickle.load(f)
   # Replay only real rollout prefill. Shared earlier steps are prefixes of the final prompt.
   prompts=[];expanded=[]
   for s in states:
    ids=s['ids'];last,assistant=s['segments'][-1]
    if assistant:ids=ids[:-len(last)]
    else:continue
    prompts.append(dict(prompt_token_ids=raw_image_prompt(ids,s['grid'],proc),multi_modal_data={'image':s['images']}))
    expanded.append(ids)
   def warm(ps,ledger):
    engine.reset_prefix_cache();engine.llm_engine.reset_mm_cache()
    start=time.monotonic()
    out=engine.generate(ps,SamplingParams(temperature=0,max_tokens=1,detokenize=False),use_tqdm=False)
    assert all(list(a.prompt_token_ids)==x for a,x in zip(out,ledger,strict=True))
    return time.monotonic()-start
   if rank==0:
    _,req=plan(states,mm,tok,cap.proto,cap.exclude_trajectory)
    warm(prompts[:4],expanded[:4])
    mini=[x for x in req if x[4]['group']=='G2'][:4]+[x for x in req if x[4]['group']=='G4'][:1]
    assert all(x!=None for x in score_batch(engine,proc,mini,Counter()))
    print('primed',len(mini),flush=True)
   for j,mode in enumerate((['raw','neutral'] if rank%2==0 else ['neutral','raw'])):
    prep=warm(prompts,expanded)
    print('warm',rank,mode,prep,flush=True)
    torch.cuda.synchronize()
    t=time.monotonic()
    rows,req=plan(states,mm,tok,cap.proto,cap.exclude_trajectory)
    t1=time.monotonic()
    if mode=="neutral":req=collapse(rewrite(req,tok),rows,states)
    t2=time.monotonic()
    stats=Counter()
    missed=fill(rows,req,lambda batch:score_batch(engine,proc,batch,stats))
    torch.cuda.synchronize()
    end=time.monotonic()
    assert missed==0 and len(req)<=hist['requests']
    with open(f'paths{rank}_{mode}.jsonl','x') as f:
     for idx,(row,st) in enumerate(zip(rows,states,strict=True)):
      counts=[[len(a['caption']),len(a['box'])] for a in row.get('masks',[])]
      if counts:assert len(counts)==len(row['gold'])-1==len(st['images'])-1
      item={k:row[k] for k in ('qid','kind','Y','excluded','status')}
      item.update(rep=idx%8,n=len(st['images'])-1,gold=row.get('gold'),counts=counts,terminal=st['terminal'],policy=sum(len(x) for x,y in st['segments'] if y))
      print(json.dumps(item),file=f)
    assert stats["short"]+stats["mc"]==len(req) and (mode=="neutral" or len(req)==hist["requests"])
    assert all(x['status']!='missing_gold' for x in rows)
    body_tokens=sum(len(ids)+sum(map(len,suffix(tok,k,target)[:2])) for ids,grid,images,k,target,limit in req if target['group']=='G4')
    mc_tokens=stats['input_tokens']-body_tokens
    assert 0<=stats['cached_tokens']<=mc_tokens
    # Match score multisets within a question and depth (training reordered actors across ranks).
    gold={};orig={}
    for source,bank in ((rows,gold),(refs,orig)):
     for r in source:
      values=(r.get('fw') or {}).get('gold',[]) if bank is orig else r.get('gold',[])
      for k,v in enumerate(values):bank.setdefault((r['qid'],k),[]).append(v)
    assert orig.keys()==gold.keys()
    diff=[abs(x-y) for a in orig for x,y in zip(sorted(orig[a]),sorted(gold[a]),strict=True)]
    rec=dict(rank=rank,mode=mode,position=j,warm_s=prep,warm_n=len(prompts),plan_s=t1-t,rewrite_s=t2-t1,elapsed_s=end-t,forward_s=end-t2,mc_s=end-t2-stats['body_seconds'],mc_tokens=mc_tokens,body_tokens=body_tokens,mc_hit=stats['cached_tokens']/mc_tokens,mc_new=mc_tokens-stats['cached_tokens'],logical=len(diff),requests=len(req),saved_again=hist["requests"]-len(req),missed=missed,**stats)
    if mode=='raw':
     rec['max_abs']=max(diff);rec['mean_abs']=sum(diff)/len(diff)
     rec['token_diff']=stats['input_tokens']-hist['input_tokens']
    print('RESULT',json.dumps(rec),flush=True)
    with open('speed.jsonl','a') as f:print(json.dumps(rec),file=f)
  for rank in range(4):run(rank)
 finally:
  engine.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
