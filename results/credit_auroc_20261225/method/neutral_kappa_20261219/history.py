from credit import kappa_group
import json,math
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd
root=Path('../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw/formal_v1_grpo')
hist=next(root.glob('signed*/cost_rollouts.jsonl'))
def groups():
 g=defaultdict(list)
 for r in map(json.loads,hist.open()):
  g[r['uid']].append(r)
  if len(g[r['uid']])==8:yield g.pop(r['uid'])
 assert not g
def main():
 stats=defaultdict(Counter);num=0
 for group in groups():
  if group[0]['step']==1:continue
  a=[r for r in group if r.get('fw') and not r['excluded']]
  if not a:continue
  gs=[t['fw']['gold'] for t in a]
  tau,z=kappa_group(gs)
  _,plain=kappa_group(gs,False)
  for r,k,j in zip(a,z,plain,strict=True):
   u=r['fw'];b=u['base'];num+=len(k)
   assert len(k)==len(u['actual_delta'])==r['C']
   mixed=not r['Y'] and b<0
   if mixed:assert abs(b)>.35354
   for tag,v in [('SG',u['actual_delta']),('noFloor',j),('floor',k)]:
    item=stats[tag,1 if len(k)==1 else 2]
    mass=math.fsum(map(abs,v))
    item['paths']+=1;item['total_l1']+=mass
    if len(k)==1 and 0<abs(u['S'][0])<=.001:
     item['tiny']+=1;item['tinyfull']+=int(mass>=1-1e-9)
    if mixed:
     item["mixpaths"]+=1;item["mixsum"]+=mass;item["mixmean"]=item["mixsum"]/item["mixpaths"]
     item['mixed_wrong']+=len(k)
     for lam in ([1] if tag=='SG' else [.3,.4,.5]):
      item['flip'+str(lam)]+=sum(b+lam*x>0 for x in v)
 assert num==188643
 x=pd.DataFrame([dict(method=m,length=l,avg=c['total_l1']/c['paths'],**c) for (m,l),c in stats.items()])
 x.to_csv('history.csv',index=False);print(x.round(5).to_string(index=False))
if __name__=='__main__':main()
