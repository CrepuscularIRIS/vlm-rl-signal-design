"""Reprice the archived field counts only. No inference, updates, or writes to a training package."""
from collections import defaultdict,Counter
from pathlib import Path
import gzip,json,statistics,math,numpy as np
here=Path(__file__).resolve().parent
t=here.parents[1]/'ideaspark_run/condition-continue-credit/pair_credit_20261222_v1'
config=json.loads((t/'LEDGER.jsonl').read_text().splitlines()[0])
beta=config['beta']
assert beta==1 and config['B0'] and not config['overturn']
g=defaultdict(list)
for r in map(json.loads,gzip.open(t/'receipts/old_joint.jsonl.gz')):g[r['uid']].append(r)
v=[];c=Counter(); groups=set()
for h,G in g.items():
 wins=sum(r['Y'] for r in G);assert len(G)==8
 if not 0<wins<8:continue
 valid=[r['Y'] for r in G if r['terminal'] not in ('length','context_limit','no_answer')]
 a=(1-statistics.mean(valid))/(statistics.stdev(valid)+1e-6) if len(valid)>1 else 0
 for r in G:
  if not r['Y'] or r['terminal'] in ('length','context_limit','no_answer') or r['C']<2:continue
  if 'fw' not in r:c['missing']+=1;continue
  f=r['fw'];p=f['gold'];L=[sum(k) for k in zip(f['caption_tokens'],f['box_tokens'],f['source_tokens'])]
  n=r['policy_tokens'];tau=config['bands'][r['kind']]
  js=[j for j in range(1,len(p)-1) if abs(p[j]-p[j-1])<=tau and p[j+1]>max(p[j-1],p[j])+tau]
  c['eligible_read']+=1
  if not js:continue
  j=js[0];c['selected']+=1;c[r['kind']]+=1;c['multi']+=len(js)>1;c['zero']+=a==0
  c['recomputed_changed']+=abs(r['stock']-a)>1e-5
  groups.add(h)
  x,y=beta*.25/L[j-1],beta*.75/L[j]
  assert math.isclose(x*L[j-1]+y*L[j],beta)
  if a>0:v.append((a,n,L[j-1],L[j],beta/L[j],x,beta/L[j]/a,x/a,beta/n/a,.25*beta/n/a))
c.update(groups_selected=len(groups),raw_groups=len(g))
prev=json.loads((t/'receipts/replay.json').read_text())
assert all(c[key]==prev[key] for key in ['selected','multi','G2','G4'])
vals={name:np.percentile(x,[10,50,90]).tolist() for name,x in zip('AY N Lprev Lnext Imm Prev Imm_over_A Prev_over_A sum_over_A shifted_over_A'.split(),zip(*v))}
supply=json.loads((t/'receipts/supply.json').read_text())
z=supply['counts']
assert sum(supply['selected_by_step'].values())==z['G2_selected']+z['G4_selected']
print(json.dumps(dict(batch=c,quantiles_10_50_90=vals,K0_history=z),indent=2))
