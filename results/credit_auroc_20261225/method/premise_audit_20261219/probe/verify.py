import pandas as pd,json,itertools,hashlib,collections
from pathlib import Path
u=pd.read_csv('paired.csv')
a=[]
for m in ['A51','B51','SG51']:
 ref={z['case']['uid']:z['case']['answer'] for z in json.load(open(m+'.json'))}
 for x in map(json.loads,open('receipt/'+m+'_results.jsonl')):
  assert x['y']==int(x['legal'] and x['ans']==ref[x['uid']])
  assert x['seed']==int(hashlib.sha256(('f4|20261219|'+x['uid']+'|'+str(x['rep'])).encode()).hexdigest()[:7],16)
  a.append(x)
s=pd.DataFrame(a);assert len(s)==1152
print(pd.crosstab([s.variant],s.finish))
print('all no success',len(u[(u.raw+u.neutral+u.supplement)==0]))
print('same wrong',sum(x.legal.all() and x.ans.nunique()==1 and x.y.sum()==0 for k,x in s.groupby(['arm','uid'])))
print('per question concentration')
z=u.groupby('uid')[['caption','detail']].sum()
print(z.sort_values('caption',ascending=False).head(4));print(z.sort_values('detail',ascending=False).head(4))
print('loo',((z.sum()-z)/(31*12)*100).agg(['min','max']))
print('zero raw',pd.crosstab(u.raw.eq(0)&u.neutral.eq(0),u.supplement))
for col in ['raw','neutral','supplement']:
 print(col,'above 3',sum(u[col]>=3),'one',sum(u[col]==1),'2',sum(u[col]==2))
print('nonzero neutral after raw zero',((u.raw==0)&(u.neutral>0)).sum())
for a,b in [('raw','neutral'),('neutral','supplement')]:
 for minimum in [1,3]:
  print(a,b,minimum,'gain, loss',sum((u[a]==0)&(u[b]>=minimum)),sum((u[a]>=minimum)&(u[b]==0)))
x=s.pivot(index=['arm','uid','rep'],columns='variant',values='y')
y=s.pivot(index=['arm','uid','rep'],columns='variant',values='legal')
for a,b in [('raw','neutral'),('neutral','supplement')]:
 v=x[y[a]&y[b]];print(a,b,'both valid',len(v),v[b].sum()-v[a].sum(),v[b].mean()-v[a].mean())
print(u.groupby('bench')[['caption','detail']].sum())
print('arm n group distribution')
print(pd.crosstab(u.arm,u.primary));print(u[u.primary=='V'].groupby('arm')[['raw','neutral','supplement']].sum())
print(u[u.dual.eq(1)][['arm','uid','primary','raw','neutral','supplement']].to_string(index=False))
