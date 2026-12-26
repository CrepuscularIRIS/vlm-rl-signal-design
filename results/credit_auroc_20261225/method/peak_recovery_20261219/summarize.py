import json
import numpy as np, pandas as pd
from pathlib import Path
p=Path('../../ideaspark_run/condition-continue-credit/behavior_testbed/three_state_passk_pilot_20261203')
cases={r['uid']:r for r in json.load(open(p/'panel.json'))}
checks=json.load(open('checked.json'))
records=list(map(json.loads,open('direct.jsonl')))
assert len(records)==480
f=pd.DataFrame(records)
assert f.groupby(['uid','arm']).rep.apply(lambda v:set(v)==set(range(8))).all()
assert f.uid.nunique()==12 and set(f.arm)=={'C','M','MC','MB','CM'}
assert all(r['prefix']==checks[r['uid']][r['arm']]['sha'] for r in records)
assert not f[f.valid==False].Y.sum()
f['answer']=[r['parsed'].get('answer','') for r in records]
f[['uid','arm','rep','seed','Y','valid','finish','answer']].to_csv('direct.csv',index=False)
old=pd.DataFrame([r for r in map(json.loads,open(p/'SFT.jsonl')) if r['arm']=='C_direct'])
print('previous C vs current',old.Y.sum(),f[f.arm=='C'].Y.sum())
q=f.groupby(['uid','arm']).Y.sum().unstack()
v=f.groupby(['uid','arm']).valid.sum().unstack()
q['gold']=[cases[u]['gold'] for u in q.index]
q['question']=[cases[u]['question'] for u in q.index]
b=pd.read_csv('behavior.csv')
q['common']=b.groupby('uid').common.first()
for model,d in b[b.state=='M'].groupby('model'):
 q['natural_'+model]=d.groupby('uid').y.sum()
q.to_csv('families.csv');v.to_csv('valid.csv')
rng=np.random.default_rng(20261219)
rows=[]
for name,t in [('all',q),('common',q[q.common])]:
 for a in ['C','M','MC','MB','CM']:
  x=t[a].sum();n=len(t)*8;legal=v.loc[t.index,a].sum()
  rows.append([name,a,n,x,x/n,legal,int((t[a]>=1).sum()),int((t[a]>=6).sum())])
o=pd.DataFrame(rows,columns='scope arm n right acc legal reachable stable'.split())
o.to_csv('direct_summary.csv',index=False)
print(o.to_string(index=False))
out=[]
for name,t in [('all',q),('common',q[q.common])]:
 for a,b0 in [('MC','MB'),('MC','CM'),('MC','M'),('MC','C'),('CM','C'),('MB','M'),('MC','natural_SFT')]:
  x=(t[a]-t[b0]).values/8
  l,h=np.quantile(x[rng.integers(len(x),size=(20000,len(x)))].mean(axis=1),[.025,.975])
  out.append([name,a,b0,len(x),x.mean(),l,h,(x>0).sum(),(x==0).sum(),(x<0).sum()])
o=pd.DataFrame(out,columns='scope a b n diff lo hi better tie worse'.split())
o.to_csv('diff.csv',index=False)
print(o.round(4).to_string(index=False));print(q.drop(columns=['question','gold']).to_string())
