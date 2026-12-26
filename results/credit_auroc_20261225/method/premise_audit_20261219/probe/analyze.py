from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
r=Path('receipt')
def read(x):return int((r/x).read_text())
assert read('sequence.exit')==0
arms=['A51','B51','SG51']; stages=['raw','neutral','supplement']
for l in (r/'inputs.sha256').read_text().splitlines():
 h,f=l.split()
 if not f.startswith('/'):assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
chosen=json.load(open('chosen.json'))['chosen']
assert len(set(chosen))==32
base=[];samples=[];elapsed={}
for m in arms:
 assert read(m+'.exit')==0
 elapsed[m]=read(m+'.finish')-read(m+'.start')
 xs=json.load(open(m+'.json'));c=json.load(open(r/(m+'_pf.json')))
 assert len(c)==96 and [x['case']['uid'] for x in xs]==chosen
 for i,x in enumerate(xs):
  u=x['case']['uid'];a,b,d=c[i*3:i*3+3]
  assert all(z['uid']==u and z['arm']==m and z['variant']==k for z,k in zip([a,b,d],stages))
  assert a['pixel']==b['pixel']==d['pixel'][:len(a['pixel'])] and len(d['pixel'])==len(a['pixel'])+len(x['gs'])
  assert len({a['ids'],b['ids'],d['ids']})==3
  base.append(dict(arm=m,uid=u,sha=x['sha'],bench=x['case']['benchmark'],crops=len(x['t']),ref=str(x['case']['answer']),**x['geometry']))
 z=list(map(json.loads,open(r/(m+'_results.jsonl'))));assert len(z)==384 and all(t['arm']==m for t in z)
 samples+=z
print('gpu',elapsed,sum(elapsed.values())/3600)
assert sum(elapsed.values())<7200
s=pd.DataFrame(samples);k=['uid','arm']
assert not s.duplicated(k+['variant','rep']).any() and set(s.rep)==set(range(4)) and set(s.variant)==set(stages)
assert (s.groupby(['uid','rep']).seed.nunique()==1).all()
print(pd.crosstab([s.arm,s.variant],s.legal))
print('truncated',sum(s.finish=='length'))
t=pd.DataFrame(base).merge(s.pivot_table(index=k,columns='variant',values='y',aggfunc='sum'),on=k,validate='1:1')
assert len(t)==96 and t.sha.nunique()==32 and t.groupby('uid').sha.nunique().max()==1 and not t[stages].isna().any().any()
t['caption']=t.neutral-t.raw;t['detail']=t.supplement-t.neutral
if Path('../trajectories.csv').exists():
 t=t.merge(pd.read_csv('../trajectories.csv',low_memory=False)[k+['primary','dual','submitted','family','validwrong']],on=k,validate='1:1')
 assert len(t)==96 and t.validwrong.sum()==96 and t.family.nunique()==32
t.to_csv('paired.csv',index=False)
rng=np.random.default_rng(20261219)
ids=np.column_stack([rng.integers(i,i+16,size=(3000,16)) for i in (0,16)])
rows=[]
def add(sub,x,ci=False):
 if x.empty:return
 z=dict(subset=sub,items=x.uid.nunique(),paths=len(x))
 for v in stages+['caption','detail']:
  z[v]=x[v].sum();z[v+'_pct']=x[v].mean()*25
  if v in stages:
   z[v+'_any']=sum(x[v]>0);z[v+'_3plus']=sum(x[v]>=3)
  else:
   z[v+'_up']=sum(x[v]>0);z[v+'_down']=sum(x[v]<0)
   z[v+'_up2']=sum(x[v]>=2);z[v+'_down2']=sum(x[v]<=-2)
  if ci:
   a=x.groupby('uid')[v].mean().reindex(chosen).values*25
   z[v+'_lo'],z[v+'_hi']=np.quantile(a[ids].mean(1),[.025,.975])
 rows.append(z)
add('all',t,True)
for m in arms:add(m,t[t.arm==m],True)
for b,x in t.groupby('bench'):add(b,x)
for a in [0.5,.9,1.]:
 add(f'ge{a}',t[t.min_each>=a]);add(f'lt{a}',t[t.min_each<a])
add('zero_any',t[t.min_each==0]);add('all_positive',t[t.min_each>0])
if 'primary' in t:
 for cat,x in t.groupby('primary'):add(cat,x)
 add('dual',t[t.dual>0])
d=pd.DataFrame(rows);d.to_csv('stats.csv',index=False)
print(d[['subset','items','paths','raw','neutral','supplement','raw_any','neutral_any','supplement_any','caption_pct','detail_pct']].round(2).to_string(index=False))
print(d.iloc[:4].filter(regex='subset|caption_|detail_').round(2).to_string(index=False))
print(pd.crosstab(t.raw,t.neutral));print(pd.crosstab(t.neutral,t.supplement))
print(t.loc[(t.caption.abs()>=3)|(t.detail.abs()>=3),['arm','uid','min_each']+stages].to_string(index=False))
print('zeros',sum(t[stages].sum(axis=1)==0),'joint',sum((t.raw==0)&(t.neutral==0)&(t.supplement>0)))
