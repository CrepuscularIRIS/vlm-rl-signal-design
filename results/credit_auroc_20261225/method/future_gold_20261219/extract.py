"""Read-only remote export. Do not assume ordering of the advantage batch."""
import json,gzip,sys
from pathlib import Path
base=Path('../../signed_gold_8_20261218_v1/resume51/train_trace')
rows=[]
for rank in range(4):
 for j,l in enumerate(open(base/f'rank{rank}.jsonl')):
  if j<3072:continue
  if j>=4608:break
  x=json.loads(l); assert x['sample_index']==j%8
  rows.append([9+j//512,x['qid'],x['sample_index'],len(x['delivered_boxes_abs'])-1,x['terminal'],sum(len(t['token_ids']) for t in x['segments'] if t['policy'])])
ledger=[]
for l in open('cost_rollouts.jsonl'):
 t=json.loads(l)
 if t["step"]>17:continue
 if t['step']<15:continue
 ledger.append([t['step'],t['qid'],t['i'],t['C'],t['terminal'],t['policy_tokens'],t['Y'],t.get('kind'),t.get('fw',{}).get('gold')])
from collections import Counter
print(Counter(x[0] for x in rows),Counter(x[0] for x in ledger),file=sys.stderr)
sys.stdout.buffer.write(gzip.compress(json.dumps([rows,ledger],separators=(',',':')).encode(),mtime=0))
