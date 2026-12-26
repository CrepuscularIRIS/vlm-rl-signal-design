"""Run via ssh stdin in formal_v1_grpo. Read-only matched rollout slice."""
import json,sys,gzip
from pathlib import Path
arms=dict(A="sc_ab_20261204T164351Z_A",B="sc_ab_20261204T164351Z_B",K="sg_hybrid_k0_q4b_20261219_v1",P="sg_hybrid_k0_pure_q4b_20261220_v1")
with gzip.open(sys.stdout.buffer,'wt',compresslevel=2) as out:
 for arm,path in arms.items():
    for row in open(Path(path)/"cost_rollouts.jsonl"):
        d=json.loads(row)
        if d['step']>14:break
        fw=d.get('fw') or {}
        print(json.dumps([arm,d['step'],d['qid'],int(d['Y']),d['C'],d['gate'],d['delta'],d['terminal'],d['stock'],fw.get('actual_delta',[]),d.get('raw_all',0),d.get('kind','')],separators=(',',':')),file=out)
