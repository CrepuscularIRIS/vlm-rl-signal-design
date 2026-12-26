import numpy as np,pandas as pd,json,sys
from pathlib import Path
from itertools import combinations
ctx=Path('../premise_audit_20261219')
p=Path('../gold_paths_20261219')
def read(f):return [json.loads(l) for l in open(f)]
def ci(d,v):
 f=pd.Series(np.array(v)).groupby(d.family.to_numpy()).mean().to_numpy()
 j=np.random.default_rng(20261219).integers(0,len(f),(10000,len(f)))
 return [round(float(x),5) for x in [f.mean(),*np.quantile(f[j].mean(axis=1),[.025,.975])]]
def stat(a,b):
 # Different replicate indices avoid coupling due to identical matched seeds.
 w=lambda x,y:np.mean([u!=v for i,u in enumerate(x) for j,v in enumerate(y) if i!=j])
 return w(a,a),w(b,b),w(a,b),w(a,b)-.5*(w(a,a)+w(b,b))
def metrics(a,b,ref):
 assert len(a)==len(b)==4
 wa,wb,cross,excess=stat(a,b)
 return dict(R0=wa,N0=wb,across=cross,excess=excess,raw=a.count(ref),neu=b.count(ref),dx=(b.count(ref)-a.count(ref))/4,
  keptwrong=len(set(a))==1 and a[0] not in [ref,'!'],diffwrong=len(set(a))==len(set(b))==1 and a[0]!=b[0] and not set([ref,'!'])&set(a+b),
  valid='!' not in a+b,R=''.join(a),N=''.join(b))
meta=pd.read_csv(p/'three_arm.csv').set_index(['arm','uid'])
cols=[]
for arm in ['A51','B51','SG51']:
 g={(x['uid'],x['variant']):x for x in read(p/'receipt_gold'/(arm+'.jsonl'))}
 out={(x['uid'],x['variant'],x['rep']):x for x in read(ctx/'probe/receipt'/(arm+'_results.jsonl'))}
 assert len(g)==96 and len(out)==384
 for (m,u),q in meta.loc[[arm]].iterrows():
  x,y=g[u,'raw'],g[u,'neutral']
  assert x['pixel']==y['pixel'] and x['options']==y['options'] and x['arm']==arm
  v,w=[np.array(r['probs']) for r in [x,y]];ix=x['options'].index(q.ref)
  assert np.allclose([v[ix],w[ix]],[q.rlast,q.mlast])
  assert all(out[u,'raw',i]['seed']==out[u,'neutral',i]['seed'] for i in range(4))
  def get(z):return z['ans'] if z['legal'] and z['ans'] in x['options'] else '!'
  a,b=[[get(out[u,k,i]) for i in range(4)] for k in ['raw','neutral']]
  o=metrics(a,b,q.ref)
  assert o['raw']==q.Fraw and o['neu']==q.Fneutral
  cols.append(dict(uid=u,family=q.family,arm=arm,ref=q.ref,T=q['T'],**o,G=v[ix],M=w[ix],D=w[ix]-v[ix],TV=np.abs(v-w).sum()/2,L2=((v-w)**2).sum()/2,
    topflip=v.argmax()!=w.argmax(),gaplog=np.log(w[ix])-np.log(v[ix]),rawtop=x['options'][v.argmax()],neutop=x['options'][w.argmax()]))
d=pd.DataFrame(cols)
assert len(d)==96 and d.family.nunique()==32
d['absD']=d.D.abs();d['abslog']=d.gaplog.abs()
d.to_csv('histories.csv',index=False)
def describe(s,name):
 print(name,len(s),s.family.nunique(),s.raw.sum(),s.neu.sum(),'up/down/equal',sum(s.dx>0),sum(s.dx<0),sum(s.dx==0),'both zero',sum((s.raw+s.neu)==0),'wrong->different wrong 4/4',s.diffwrong.sum())
 for f in ['R0','N0','across','excess','dx']:print(f,ci(s,s[f]))
describe(d,'all')
describe(d[d.valid],'legal 8')
describe(d[d.raw+d.neu==0],'no correct')
for a,s in d.groupby('arm'):describe(s,a)
print(d[d.diffwrong][['uid','arm','R','N','ref','D','TV']])
print('top change',pd.crosstab(d.topflip,np.sign(d.dx)))
print('same gold up / different gold at .1 prior',pd.crosstab(d.D>.1,np.sign(d.dx)))
print('strong disagreement',pd.crosstab(d.TV>.1,np.sign(d.dx)))
print('association no threshold')
def corr(d,k,v):
 x=d[k].to_numpy();y=d[v].to_numpy()
 j=np.random.default_rng(20261219).integers(32,size=(10000,32))
 j=np.arange(len(d)).reshape(3,32).T[j].reshape(len(j),96)
 def c(x,y):
  x=x-x.mean(axis=-1,keepdims=True);y=y-y.mean(axis=-1,keepdims=True)
  return (x*y).sum(axis=-1)/np.sqrt((x*x).sum(axis=-1)*(y*y).sum(axis=-1))
 assert (d.family.values.reshape(3,32)==d.family.values[:32]).all()
 return np.round([c(x,y),*np.quantile(c(x[j],y[j]),[.025,.975])],4)
for x,y in [('D','dx'),('gaplog','dx'),('absD','excess'),('abslog','excess'),('TV','excess')]:print(x,y,corr(d,x,y))
print('tv vs raw',d[['TV','absD']].describe())
print(d.loc[d.uid=='o3bench:283',['arm','D','TV','gaplog','R','N']])
# Repeat batch on the same SG51 histories with identical seeds. Not independent.
sgoptions=g
q=read('../seu_guidance_20261219/receipt/SG51real.jsonl')
r=[]
for _,z in d[d.arm=='SG51'].iterrows():
 def answers(variant):
  g=sorted([x for x in q if x['uid']==z.uid and x['mode']==variant],key=lambda x:x['rep'])
  assert all(x['seed']==out[z.uid,variant,i]['seed'] for i,x in enumerate(g))
  return [x['ans'] if x['legal'] and x['ans'] in sgoptions[z.uid,variant]['options'] else '!' for x in g]
 r.append(dict(uid=z.uid,family=z.family,**metrics(answers('raw'),answers('neutral'),z.ref),old=z.excess))
r=pd.DataFrame(r)
describe(r,'repeat')
print('repeat excess corr',r.excess.corr(r.old))
r.to_csv('repeat.csv',index=False)
print('distributional L2 vs response sensitivity',corr(d,'L2','excess'))
print('mean account of sensitivity, average for comparisons')
def stats(r,c):
 print('squared error improvement vs zero',c,ci(r,2*r[c]*r.excess-r[c]**2))
stats(d,'L2')
print('difference between v and w',ci(d, d.TV-d.absD))
print('on wrong choice pairs',ci(d,((d.raw+d.neu==0)*d.excess)))
print('direction score using D and using zero as baseline, MSE gain',ci(d,2*d.D*d.dx-d.D*d.D))
print('breakdown contributions:')
for mask in [d.raw+d.neu==0,d.dx>0,d.dx<0]:
 print(sum(mask),d[mask].excess.sum()/d.excess.sum())
print('strongest excess',d.sort_values('excess',ascending=False)[['arm','uid','R','N','ref','TV','D','excess']].head(8))
# Proper prediction comparison, noise-adjusted dissimilarity and correctness impact separately.
print('raw and neutral matched replicates having different outcome labels',np.mean([a!=b for x,y in zip(d.R,d.N) for a,b in zip(x,y)]))
print('N0 - R0',ci(d,d.N0-d.R0))
# Check cross-seed estimator against a direct one-hot contrast for each seed pair.
for row in d.itertuples():
 mat=np.array([[int(a==k)-int(b==k) for k in sorted(set(row.R+row.N))] for a,b in zip(row.R,row.N)])
 assert np.isclose(row.excess,np.mean([mat[i]@mat[j] for i,j in combinations(range(4),2)])/2)
print('verified all 96 histories')
