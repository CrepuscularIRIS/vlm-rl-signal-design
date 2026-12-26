"""Descriptive slices from archived SG16 multiple-choice neutral reads only."""
from pathlib import Path
import json,csv
d=Path(__file__).resolve().parent
rows=[json.loads(r) for r in (d.parent/'commit_attention_20261218/paths.jsonl').open()]
x=[r for r in rows if r['T']>=2]
assert len(x)==129 and len({r['family'] for r in x})==43
out=[]
for untied in [False,True]:
 for right in [True,False]:
  for high in [True,False]:
   a=[r for r in x if (r['top'][1]==r['gold'])==right and (r['confidence'][1]>=.9)==high and (not untied or min(r['margin'][1:])>0)]
   def cnt(fn):return sum(int(fn(r)) for r in a)
   out.append(dict(exclude_ties=int(untied),right=int(right),high=int(high),n=len(a),families=len({r['family'] for r in a}),same_all=cnt(lambda r:len(set(r['top'][1:]))==1),next_correct=cnt(lambda r:r['top'][2]==r['gold']),last_correct=cnt(lambda r:r['top'][-1]==r['gold']),Y=cnt(lambda r:r['Y']),stable_and_Y=cnt(lambda r:len(set(r['top'][1:]))==1 and r['Y'])))
with (d/'confidence.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
assert sum(r['same_all'] for r in out[:4])==65
for tol in [.05,.1]:
 pairs=[(a,b) for a in x for b in x if a['family']==b['family'] and a['wrong1'] and b['wrong1'] and a['confidence'][1]>=.9>b['confidence'][1] and abs(a['p_gold'][1]-b['p_gold'][1])<=tol]
 print('G caliper, pairs, families, discordant next, discordant Y:',tol,len(pairs),len({a['family'] for a,b in pairs}),sum((a['top'][2]==a['gold'])!=(b['top'][2]==b['gold']) for a,b in pairs),sum(a['Y']!=b['Y'] for a,b in pairs))
