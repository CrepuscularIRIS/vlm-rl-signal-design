import numpy as np, pandas as pd
from pathlib import Path
from collections import Counter
import json
from credit import apply
R=Path('receipts')
d=pd.read_csv('replay_turns.csv',float_precision='round_trip')
assert len(d)>0
t=pd.read_csv('dose.csv')
counts=pd.read_json(R/'speed.jsonl',lines=True)
for label,x in d.groupby('reader'):
 records=[r for p in R.glob('paths?_'+label+'.jsonl') for r in map(json.loads,p.open())]
 assert len(records)==512
 allq=Counter(r['qid'] for r in records)
 assert len(allq)==64 and set(allq.values())=={8} and len(x)==971
 assert {r['qid'] for r in records if r['n']>0}==set(x.uid)
 assert sum(r['n']==0 for r in records)==27 and all((r['n']==0)==(r['gold'] is None) for r in records)
 assert sum(len(r['gold']) for r in records if r['gold'])==counts[counts['mode']==label].logical.sum()
 assert sum(len(r['counts']) for r in records)==len(x)
 stats=x.groupby(['uid','rep']).raw_diff.apply(lambda v:abs(v).sum())
 tau=stats.groupby(level=0).median()
 den=np.maximum(x.uid.map(tau),[stats[u,i] for u,i in zip(x.uid,x.rep)])
 assert np.allclose(x.tau,x.uid.map(tau))
 assert np.allclose(x.kappa,x.raw_diff/np.where(den==0,1,den))
 assert np.allclose(x.after-x.before,x.raw_diff)
 assert (x.groupby(['uid','rep']).kappa.apply(lambda s:abs(s).sum())<=1+1e-10).all()
 assert (x.caption>0).all() and (x.bbox>0).all()
 for k in [0.3,0.4,0.5]:
  fail=x[(x.y==0)&(x.base<0)]
  assert ((fail.base+k*fail.kappa)>0).sum()==t[(t.reader==label)&(t['slice']=='all')&(t.lam==k)&(t.method=='kappa')].iloc[0].flipped
 h=x[x.n==1]
 print(label,'tiny denominator <= .001',sum(tau<=.001),'of',len(tau),'one full',sum(abs(h.kappa)==1),'of',len(h),'mean t1 k',round(x[x.t==1].kappa.mean(),4),'later',round(x[x.t>1].kappa.mean(),4))
 print('tiny nonzero among 1-cut, positive or negative and full')
 print(h[(h.raw_diff.abs()<=.001)&(h.raw_diff!=0)].groupby('kind').kappa.agg(['size',lambda v:sum(v.abs()==1)]))
 print('masses where fail base<0 by length')
 print(x[(x.base<0)&(x.y==0)].groupby(['uid','rep']).agg(n=('n','first'),mass=('kappa',lambda y:abs(y).sum())).assign(multi=lambda a:a.n>1).groupby('multi').mass.agg(['size','mean']))
print('check full original path endpoint, CPU controls')
prev=pd.read_csv('../scale_probe_20261219/direction_dose.csv',index_col=0)
h=pd.read_csv('history.csv')
for l,tag in ((1,'one'),(2,'multiple')):
 one=h[(h.method=='SG')&(h.length==l)].iloc[0]
 assert np.isclose(prev.loc[tag,'sg_mass'],one.mixmean) and prev.loc[tag,'sg_pos']==one.flip1
q=pd.read_csv('first.csv')
assert len(q)==152 and q.N.sum()==1197
print('OK')
