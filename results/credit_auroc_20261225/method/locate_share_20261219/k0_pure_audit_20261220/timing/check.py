from collections import defaultdict
import json,gzip,sys
import numpy as np,pandas as pd
sys.path.insert(0,'..')
def load(f):return [json.loads(x) for x in gzip.open(f)]
roll=load('../rollouts.jsonl.gz');orig=[a for a in roll if a[0]=='P'];pure=load('pure14.jsonl.gz')
assert len(pure)==len(orig)==28672
assert not any(a['delta'] or a['gate'] for a in pure)
A=[]
for line,a in zip(orig,pure):
 t=a.get('fw') or {}
 assert line[1:]==[a['step'],a['qid'],int(a['Y']),a['C'],a['gate'],a['delta'],a['terminal'],a['stock'],t.get('actual_delta',[]),a.get('raw_all',0),a.get('kind','')]
 if a['terminal']!='answer' or not t:continue
 z=t['actual_delta'];n=a['C'];assert n==len(z)
 mu=t['mu'];sd=t['sigma']+1e-6;p=t['progress'];A.append(dict(s=a['step'],q=a['qid'],y=a['Y'],ac=a['raw_all'],kind=a['kind'],one=n==1,n=n,mu=mu,first=z[0],last=z[-1],total=sum(z),first_raw=p[0]/sd,complete=sum(p)/sd,center=-n*mu/sd,raw=sum(p),init=t['gold'][0],end=t['gold'][-1],firstg=t['gold'][1],tot1=z[0]+t['base']))
x=pd.DataFrame(A)
out=[]
for (s,q,y),v in x.groupby(['s','q','y']):
 if v.one.nunique()!=2:continue
 g=v.groupby('one').mean(numeric_only=True);d=g.loc[True]-g.loc[False]
 out.append(dict(s=s,q=q,y=y,ac=v.ac.iloc[0],kind=v.kind.iloc[0],mu=v.mu.iloc[0],short=g.loc[True,'first'],long=g.loc[False,'first'],first=d['first'],sumz=d.total,final=d.complete,price=d.center,residual=d.total-d.complete-d.center,firstG=d.firstg,finalG=d.end,init=d.init,short_neg=(v.tot1[v.one]<0).mean(),long_neg=(v.tot1[~v.one]<0).mean(),advraw=d['raw']))
t=pd.DataFrame(out);t.to_csv('within_pair.csv',index=False)
for title,v in [('step1',t[(t.s==1)&(t.y==1)]),('early',t[(t.s<=4)&(t.y==1)]),('correct',t[(t.s>=11)&(t.y==1)]),('incorrect',t[(t.s>=11)&(t.y==0)]),('allright',t[(t.s>=11)&(t.ac==1)]),('mixed success',t[(t.s>=11)&(t.y==1)&(t.ac==0)])]:
 print(title,len(v),'more first',sum(v['first']>0),'mu>0',sum(v.mu>0),'sumz>0',sum(v.sumz>0),'long better end',sum(v.advraw<0),'short higher first despite long better end',sum((v.advraw<0)&(v['first']>0)))
 print(v[['short','long','first','sumz','final','price','residual','short_neg','long_neg']].mean().round(5).to_dict())
 print(v.groupby('kind')[['firstG','finalG','init','price','sumz','final']].mean().round(4))
for m in 'ABKP':
 r=[a for a in roll if a[0]==m and 11<=a[1]<=14]; assert len(r)==8192
 print(m,'n>=1,n>=2,n>=4',*[sum(a[4]>=i for a in r) for i in [1,2,4]],'4+|2+',sum(a[4]>=4 for a in r)/sum(a[4]>=2 for a in r))
 for u,w in [(0,0),(1,1),(2,5)]:
  z=[a for a in r if u<=a[4]<=w];print('n,correct,wrong',len(z),sum(a[3]for a in z),sum(1-a[3]for a in z))
v=t[(t.s>=11)&(t.y==1)]
print('recent correct',v.kind.value_counts(),pd.crosstab(v.advraw.lt(0),v.sumz.gt(0)),v.residual.abs().max())
print('reverse by group',v[(v.advraw<0)&(v.sumz>0)].ac.value_counts())
assert all(a['lr']==[0.] and a['parameter_delta']==0 for a in json.loads(next(open('../stage_gate.jsonl')))['actor'])
