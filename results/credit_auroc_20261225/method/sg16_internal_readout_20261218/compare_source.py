"""Recover whole G8 outcomes from the partial step using original item and scorer, no model."""
import os,json
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from reward_caption import compute_score
tok=AutoTokenizer.from_pretrained(os.environ['model'],local_files_only=True)
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
group={}
for i in range(4):
    for line in (Path(os.environ['q'])/f'resume51/train_trace/rank{i}.jsonl').read_text().splitlines()[4096:]:
        x=json.loads(line);uid=x['qid']
        response=tok.decode([v for s in x['segments'] if s['policy'] for v in s['token_ids']],skip_special_tokens=True).strip() if x['terminal']=='answer' else ''
        y=compute_score([dict(ground_truth=pool[uid]['reward_model'],response=response)])[0]
        a=group.setdefault(uid,[])
        assert x['sample_index']==len(a)
        a.append(int(y))
assert len(group)==64 and all(len(z)==8 for z in group.values())
Path('source_g8.json').write_text(json.dumps(group))
