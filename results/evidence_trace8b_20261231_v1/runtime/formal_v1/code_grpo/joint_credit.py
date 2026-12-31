"""Terminal scores on the current rollout engine. No weight swaps."""
import json,os,time,math,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from array import array
import torch

def option_log(lp,j):
    top=max(lp)
    return (lp[j]-top)-math.log(math.fsum(math.exp(x-top) for x in lp))

def score_batch(engine,proc,requests,stats,*,cache=None,with_log=False):
    from caption_contracts import raw_image_prompt
    from depth_body import suffix,combine
    from vllm import SamplingParams
    vals=[None]*len(requests)
    jobs=[]
    for i,(ids,grid,images,k,target,limit) in enumerate(requests):
        pre,body,j=suffix(proc.tokenizer,k,target)
        mc=j is not None
        tail=[] if mc else body
        exp=ids+pre+tail
        if len(exp)+1+int(mc)>limit:continue
        if not mc:
            import body_reader
            start=time.perf_counter()
            vals[i]=body_reader.score(proc,images,grid,exp,body,cache=cache)
            if with_log:
                logp=vals[i]
                vals[i]=(math.exp(logp),logp) if math.isfinite(logp) and logp<=0 else None
            stats['body_seconds']+=time.perf_counter()-start
            stats['short']+=1
            stats['physical']+=1
            stats['batches']+=1
            stats['input_tokens']+=len(exp)
            continue
        item=dict(prompt_token_ids=list(raw_image_prompt(ids,grid,proc))+pre+tail,
                  multi_modal_data={'image':images})
        jobs.append((i,item,exp,body,j))
        stats['mc']+=1
        stats['mc_input_tokens']+=len(exp)

    def run(batch,mc):
        opts=dict(logprobs=20) if mc else dict(prompt_logprobs=1)
        for st in range(0,len(batch),32):
            block=batch[st:st+32]
            stats['physical']+=len(block)
            stats['batches']+=1
            outputs=engine.generate([x[1] for x in block],SamplingParams(
                temperature=0,max_tokens=1,detokenize=False,**opts),use_tqdm=False)
            for o,(i,item,exp,body,j) in zip(outputs,block,strict=True):
                assert list(o.prompt_token_ids)==exp
                stats['cached_tokens']+=int(getattr(o,'num_cached_tokens',0) or 0)
                stats['input_tokens']+=len(exp)
                yield o,i,item,exp,body,j

    missing=[]
    options={}
    for o,i,item,exp,body,j in run(jobs,True):
        top=o.outputs[0].logprobs[0]
        lp=[float(top[t].logprob) if t in top else None for t in body]
        options[i]=(lp,j)
        for pos,(t,v) in enumerate(zip(body,lp)):
            if v is None:
                # Teacher-force only absent labels, never impute from the top-20 floor.
                inp=dict(item,prompt_token_ids=item['prompt_token_ids']+[t])
                missing.append((i,inp,exp+[t],[t],pos))
    stats['mc_fallback']+=len(missing)
    for o,i,item,exp,body,j in run(missing,False):
        lp=[float(d[t].logprob) for d,t in zip(o.prompt_logprobs[-len(body):],body,strict=True)]
        options[i][0][j]=lp[0]
    for i,(lp,j) in options.items():
        p=combine(lp,j)
        vals[i]=(p,option_log(lp,j)) if with_log else p
    return vals

from fw_rollout import prepare
