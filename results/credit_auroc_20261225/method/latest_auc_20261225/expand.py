"""Frozen B16 four-draw forced-commit audit on the registered panel, no optimizer."""
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

import run_train_sgr as R
from caption_contracts import raw_image_prompt
from view import latest

D=Path(__file__).resolve().parent
bank=D.parent/'soft_anchor_s2_independent_20261208'
P=R.P

def main(rank):
    plan=json.loads((D/'design.json').read_text())
    by=defaultdict(list)
    for e in plan:by[e['uid']].append(e)
    pool={r['uid']:r for r in pq.read_table(P.POOL).to_pylist() if r['uid'] in by}
    frozen={r['uid']:r for r in json.loads((bank/'panel.json').read_text())}
    uids=sorted(by)[rank::4]
    proc=AutoProcessor.from_pretrained(os.environ['B16'],local_files_only=True)
    eng=LLM(model=os.environ['B16'],dtype='bfloat16',max_model_len=32768,max_num_seqs=48,max_num_batched_tokens=16384,gpu_memory_utilization=.65,limit_mm_per_prompt={'image':6},enable_prefix_caching=True,disable_log_stats=True,seed=42,mm_processor_cache_gb=2)
    for uid in uids:
        samples=by[uid]
        out=D/'expanded'/(hashlib.sha256(uid.encode()).hexdigest()+'.json')
        if out.exists():continue
        trace=bank/'traces'/samples[0]['file']
        assert R.sha(trace)==samples[0]['trace_sha']
        row=pool[uid];assert R.sha(row['images'][0])==frozen[uid]['sha']
        traj={t['rep']:t for t in json.load(gzip.open(trace,'rt'))}
        selected=defaultdict(list)
        for e in samples:selected[e['rep']].append(e)
        items=[]
        for rep,events in selected.items():
            tr=traj[rep]
            h=R.init(proc,row)
            states={0:P.fork(h)}
            turns=[ids for ids,a in tr['segments'] if a]
            for j,ids in enumerate(turns):
                k=h['env'].crops
                P.advance(h,proc,ids,'length' if j==len(turns)-1 and tr['end']=='length' else 'stop')
                if len(h['images'])-1>k:states[k+1]=P.fork(h)
            assert json.loads(json.dumps(P.snapshot(h)))==tr['snapshot']
            assert list(states)==list(range(len(tr['snapshot']['views'])))
            levels=None
            requests=[];params=[];jobs=[]
            for e in events:
                for side,k in [('pre',e['k']-1),('post',e['k'])]:
                    st=latest(states[k]); header=proc.tokenizer.encode(f'<think>\nStep {k+1} | commit\n',add_special_tokens=False)
                    for i in range(4):
                        seed=P.seed('ordinal-zoom-F4',e['id'],side,i)
                        requests.append(dict(prompt_token_ids=raw_image_prompt(st['ids'],st['grid'],proc)+header,multi_modal_data={'image':st['images']}))
                        params.append(SamplingParams(temperature=.7,top_p=1.,top_k=-1,max_tokens=min(P.train.TURN_MAX_TOKENS,st['cap']-len(st['ids']))-len(header),seed=seed,detokenize=False,logit_bias={int(proc.image_token_id):-100}))
                        jobs.append((e['id'],side,st,header,seed))
            answers=defaultdict(lambda:defaultdict(list))
            for job,o in zip(jobs,eng.generate(requests,params,use_tqdm=False),strict=True):
                ident,side,st,header,seed=job
                assert list(o.prompt_token_ids)==st['ids']+header
                z=o.outputs[0]; ids=header+list(z.token_ids)
                temp=P.fork(states[st["env"].crops]); P.advance(temp,proc,ids,z.finish_reason)
                valid=temp['end']=='answer'
                y=P.reward(temp,row,proc) if valid else 0
                answers[ident][side].append(dict(Y=y,nimg=len(st['images']),nt=len(st['ids']),valid=valid,seed=seed,finish=z.finish_reason,text=proc.tokenizer.decode(ids,skip_special_tokens=True)))
            for e in events:
                items.append(dict(**e,answers=answers[e['id']],levels=levels))
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(uid=uid,sha=frozen[uid]['sha'],items=items),allow_nan=False))
        tmp.replace(out)
        print(uid,len(items),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
