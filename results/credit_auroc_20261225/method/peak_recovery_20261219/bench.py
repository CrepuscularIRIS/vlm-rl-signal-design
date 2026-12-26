from pathlib import Path
import json,sys
import pandas as pd,numpy as np
from math import comb
P=Path('../../ideaspark_run/condition-continue-credit/behavior_testbed')
A=P/'three_state_api_20261203'
L=P/'three_state_passk_pilot_20261203'
sys.path.insert(0,str(A.resolve()))
import metrics
api={}
for fname in ['results','ds_resume','glm_resume']:
 for r in map(json.loads,open(A/(fname+'.jsonl'))):
  key=(metrics.md(r),r['uid'],r['arm'],r['rep'])
  if key in api:assert metrics.infrastructure(api[key])
  api[key]=r
assert len(api)==792 and not any(map(metrics.infrastructure,api.values()))
cells=[]
def add(m,r,n):
 if r['arm'] not in ['C','B','M','T','C_ref']:return
 cells.append([m,r['uid'],r['arm'],r['rep'],r['Y'],int(r['terminal']=='answer'),n])
for (m,_,_,_),r in api.items():add(m,r,sum(t['status']=='crop' for t in r['turns']))
for m in ['SFT','GRPO']:
 for r in map(json.loads,open(L/(m+'.jsonl'))):add(m,r,len(r.get('views',[]))-2 if r.get('views') else 0)
t=pd.DataFrame(cells,columns='model uid state rep y valid n'.split())
assert not t.duplicated(['model','uid','state','rep']).any() and t.groupby('model').size().eq(396).all()
common=t[t.state=='C_ref'].groupby('uid').y.min()
u=common[common==1].index
assert len(u)==7
t=t[t.state!='C_ref'].copy()
t['common']=t.uid.isin(u)
t['use']=t.n>0
t['yes']=t.use&t.y.eq(1)
t['no']=~t.use&t.y.eq(1)
t['nonanswer']=1-t.valid
t['w_after']=t.use&t.valid.eq(1)&t.y.eq(0)
t['w_direct']=~t.use&t.valid.eq(1)&t.y.eq(0)
assert (t.y+t.w_after+t.w_direct+t.nonanswer==1).all()
t.to_csv('behavior.csv',index=False)
rows=[]
for name,q in [('all',t),('common',t[t.common])]:
 for (m,s),z in q.groupby(['model','state']):
  a=z.groupby('uid').y.sum()
  d=dict(scope=name,model=m,state=s,N=len(z),success=z.y.sum(),used=z.use.sum(),after=z.yes.sum(),direct=z.no.sum(),wrongAfter=z.w_after.sum(),wrongDirect=z.w_direct.sum(),other=z.nonanswer.sum(),cost=z.n.mean(),reachable=(a>0).sum(),mixed=a.between(1,7).sum(),stable=(a>=6).sum())
  for k in [1,2,4,8]:d['pass'+str(k)]=np.mean([1-comb(8-v,k)/comb(8,k) for v in a])
  rows.append(d)
o=pd.DataFrame(rows)
o.to_csv('bench.csv',index=False)
print(o.query('state=="M" or (state=="C" and scope=="all")').round(3).to_string(index=False))
t.groupby(['uid','common','state','model'])[['y','use','yes','no','w_after','w_direct','nonanswer']].sum().to_csv('bench_families.csv')
