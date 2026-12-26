"""Re-score raw train trajectories in original slot order; no model inference."""
import json,os,sys
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from reward_caption import compute_score
tok=AutoTokenizer.from_pretrained(os.environ['model'],local_files_only=True)
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
group={}
for i in range(4):
    for j,line in enumerate((Path(os.environ['q'])/f'resume51/train_trace/rank{i}.jsonl').open()):
        if not 3072<=j<4096:continue
        x=json.loads(line);uid=x['qid']
        response=tok.decode([v for s in x['segments'] if s['policy'] for v in s['token_ids']],skip_special_tokens=True).strip() if x['terminal']=='answer' else ''
        y=compute_score([dict(ground_truth=pool[uid]['reward_model'],response=response)])[0]
        a=group.setdefault(uid,[])
        assert x['sample_index']==len(a)
        a.append([len(x['delivered_boxes_abs'])-1,int(y),x['terminal']])
assert len(group)==512 and all(len(z)==8 for z in group.values())
print('ORDERED',json.dumps(group))
