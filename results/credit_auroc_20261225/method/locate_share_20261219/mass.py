"""Describe archived SG coefficients and base terms, no alternative policy evaluation."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import groupby
import json,math
path=next(Path('../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl'))
d=defaultdict(Counter)
for key,rows in groupby(map(json.loads,path.open()),key=lambda x:(x['step'],x['qid'])):
 group=list(rows);assert len(group)==8
 w=int(sum(x['Y'] for x in group))
 for x in group:
  f=x.get('fw')
  if not f:continue
  z=f['actual_delta'];b=f['base'];n=len(z)
  assert n>0 and n==x['C']
  s=sum(map(abs,z))
  for label in [f'T{n}','all',('mixed' if w not in [0,8] else 'pure'),('mixed_success' if x['Y'] else 'mixed_failure') if w not in [0,8] else f'pure{w}']:
   r=d[label];r['trajectories']+=1;r['calls']+=n;r['absolute_sum']+=s;r['trajectories_above_one']+=s>1;r['calls_abs_base_ge_one']+=n*(abs(b)>=1)
   r['flips']+=sum(b*(b+a)<0 for a in z);r['flips_abs_base_ge_one']+=sum(b*(b+a)<0 and abs(b)>=1 for a in z)
for r in d.values():
 r['mean']=round(r['absolute_sum']/r['trajectories'],4);r['absolute_sum']=round(r['absolute_sum'],4)
assert d['all']['calls']==195389
print(json.dumps(d,indent=2,sort_keys=True))
