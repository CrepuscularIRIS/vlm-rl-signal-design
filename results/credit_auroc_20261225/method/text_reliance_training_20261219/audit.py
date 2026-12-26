"""Offline descriptive reuse of generated answers only. No training or model calls."""
from pathlib import Path
import json,pandas as pd,numpy as np
p=Path('../text_reliance_local_20261219')
labels=json.loads((p/'labels.json').read_text())
def ci(x):
 a=np.array(x,float); rng=np.random.default_rng(20261219)
 return np.round(100*np.quantile(rng.choice(a,(10000,len(a))).mean(1),[.025,.975]),2)
for spec in ('mapped','strict'):
 d=pd.read_csv(p/f'paired_{spec}.csv')
 records=[]
 for (model,i),g in d[d.model.isin(['SFT','A51','B51','SG51'])].groupby(['model','id']):
  x=g.sort_values('rep');assert x.rep.tolist()==[0,1,2,3,4]
  y=labels[i]['ref']; letters=[labels[i][k] for k in ('old','a','b')]
  greedy,*samples=x.answers
  for j,condition in enumerate(('orig','sub1','sub2','mask','article','neutral')):
   answers=''.join(a[j] for a in samples)
   t=j<3 and letters[j]!=y
   follows=t and greedy[j]==letters[j] and greedy[3]==y
   records.append(dict(model=model,id=i,uid=labels[i]['u'],mode=condition,gold=y,sel=follows,greedy=greedy[j],answers=answers,correct=answers.count(y),mixed=0<answers.count(y)<4,copy=answers.count(letters[j]) if t else None,invalid=answers.count('!')))
 r=pd.DataFrame(records)
 r.to_csv(f'{spec}.csv',index=False)
 print(spec)
 for m,q in r.groupby('model'):
  x=q[q.sel];print(m,'selected families',x.id.nunique(),'contexts',len(x),'mixed',x.mixed.sum(),'correct',x.correct.sum(),'copied',x['copy'].sum(),'invalid',x.invalid.sum())
  if m=='SG51':
   print(x[['id','mode','answers','correct','copy']].to_string(index=False))
   for c,z in q.groupby('mode'):
    print(c,'all wrong/mixed/all correct',sum(z.correct==0),sum(z.mixed),sum(z.correct==4),'hits',sum(z.correct),'invalid',sum(z.invalid))
   if spec=='mapped':
    for c,z in q.groupby('mode'):
     t=z[z.id.isin(x.id)]; print('matched families',c,t.id.tolist(),t.answers.tolist())
   w=q.pivot(index='id',columns='mode',values='correct')/4
   for c in ('mask','article','neutral'):
    delta=w[c]-w.orig;print(c,'delta pp',round(100*delta.mean(),2),ci(delta))
a=pd.read_csv('../seu_guidance_20261219/real_rows.csv')
assert len(a)==512 and a.groupby(['uid','mode']).size().eq(4).all()
s=a.groupby(['uid','mode']).y.sum().unstack()
print('natural common failures, four per context')
for c in s:
 z=s[c];print(c,sum(z==0),sum(z.between(1,3)),sum(z==4),sum(z))
print('raw all wrong but neutral >=1',sum((s.raw==0)&(s.neutral>0)))
s.to_csv('natural.csv')
