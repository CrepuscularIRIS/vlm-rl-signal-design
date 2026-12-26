from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,sys
from sklearn.metrics import roc_auc_score
from itertools import permutations
from collections import Counter
D=Path(__file__).resolve().parent
M=D.parent
C=M.parent/'ideaspark_run/condition-continue-credit'
N=10000;seed=20261222
base=['K0','Signed','Positive','Gate','Soft']
methods=base+['Next','Peak','Room']
out=[]; sources=[];checks={}; inputs={}
def record(f):
 inputs[str(f.relative_to(M.parent))]=hashlib.sha256(f.read_bytes()).hexdigest()
 return f
def read(f):return pd.read_csv(record(f),float_precision='round_trip')
def weights(n):return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=N).astype(float)
def CI(x):
 return np.nanpercentile(x,[2.5,97.5]) if np.isfinite(x).any() else [np.nan]*2
def add(scope,name,method,val,boot,ref,rboot,**kw):
 lo,hi=CI(boot);dl,dh=CI(boot-rboot)
 out.append(dict(panel=scope,target=name,method=method,auc=val,lo=lo,hi=hi,delta=val-ref,dlo=dl,dhi=dh,valid=np.isfinite(boot).sum(),**kw))
def make(d):
 # first observed request has no writable predecessor
 d=d.sort_values(['uid','rep','k']).reset_index(drop=True).copy()
 g=d.groupby(['uid','rep']);assert (d.k==g.cumcount()+2).all()
 assert np.allclose(g.post.shift()[d.k>2],d.pre[d.k>2],atol=1e-9) and g.y.nunique().max()==1
 d['s']=np.where(d.mc==1,d.post-d.pre,np.log(d.post)-np.log(d.pre))
 d['nxt']=g.s.shift(-1)
 d['T']=g.k.transform('max')
 d['tau']=np.where(d.mc==1,.06209738914294238,.01)
 d['flat']=(d.post-d.pre).abs()<=d.tau
 q=g.post.shift(-1)
 d['gate']=d.flat & (q-d[['post','pre']].max(axis=1)>d.tau)
 pos=d.nxt.fillna(0).clip(lower=0)
 for name,v in {'K0':0*pos,'Signed':d.nxt.fillna(0),'Positive':pos,'Gate':pos*d.gate,'Soft':(pos-d.s.abs()).clip(lower=0)}.items():
  d['in'+name]=.25*v
  d['out'+name]=g['in'+name].shift(1).fillna(0)
  d[name]=d.s+d['in'+name]-d['out'+name]
  assert np.allclose(g[name].sum(),g.s.sum(),atol=1e-10)
 d['Next']=d.nxt.fillna(0)
 d['Room']=pos
 d['Peak']=d.s+pos
 return d
def macro(scope,target,x,cols,extra={}):
 # pairwise concordance averaged per family
 if not len(x):return
 table=x.groupby('sha')[cols].mean()
 n=len(table);w=weights(n);q=table.to_numpy();bs=w@q/n;mu=q.mean(0)
 for j,m in enumerate(cols):
  add(scope,target,m,mu[j],bs[:,j],mu[0],bs[:,0],n=len(x),families=n,changed=int((x[m]!=x[cols[0]]).sum()),**extra)
 for b,v in x.groupby('bench'):
  sources.append(dict(panel=scope,target=target,bench=b,n=len(v),families=v.sha.nunique(),**v.groupby('sha')[cols].mean().mean().to_dict()))
def auc(scope,target,x,cols):
 y=x[target].to_numpy(bool);a,b=np.where(y)[0],np.where(~y)[0]
 if not len(a)*len(b):return
 fam=pd.factorize(x.sha)[0];n=fam.max()+1;w=weights(n)
 def count(v):return np.bincount(v,minlength=n)
 denom=(w@count(fam[a]))*(w@count(fam[b]))
 mat=fam[a,None]*n+fam[b]
 for j,m in enumerate(cols):
  sc=x[m].to_numpy()
  z=(1+np.sign(sc[a,None]-sc[b]))/2
  h=np.bincount(mat.ravel(),z.ravel(),minlength=n*n).reshape(n,n)
  mu=z.mean()
  assert np.isclose(mu,roc_auc_score(y,sc))
  bs=np.divide(((w@h)*w).sum(1),denom,out=np.full(N,np.nan),where=denom>0)
  if not j:ref,rb=mu,bs
  add(scope,target,m,mu,bs,ref,rb,n=len(x),families=n,positive=len(a),posfam=len(set(fam[a])),negfam=len(set(fam[b])),pairs=len(a)*len(b))
def f4():
 f=read(M/'action_likelihood_20261221/retest/F4.csv')
 d=make(f); assert len(d)==948
 g=d.groupby(['uid','rep'])
 d['nextF']=g.after.shift(-1);d['prevF']=g.before.shift(-1)
 d['now']=d.after>d.before
 d['end']=d.nextF>d.before
 d['later']=d.nextF>d.prevF
 d['late_only']=~d.now&d.end&d.later
 d['nethit']=d.nextF>=2
 d['nextlevel']=np.where(d.mc==1,g.post.shift(-1),np.log(g.post.shift(-1)))
 d['startlow']=-d.before
 d['afterlow']=-d.prevF
 d['flatNext']=d.gate.astype(float)
 d['SoftIn']=d.inSoft
 d['GateIn']=d.inGate
 d['PosIn']=d.inPositive
 d['R0']=d.K0
 d.to_csv(D/'f4_scores.csv',index=False)
 for m,tag in [(1,'MC'),(0,'SA')]:
  sub=d[d.mc==m]
  p=sub[sub.nxt.notna()].copy()
  if m:assert len(p)==541 and p.gate.sum()==71
  print(tag,len(p),p.bench.value_counts().to_dict(),p.gate.sum())
  auc(tag+'_all','now',sub,base)
  for t in ['now','end','later','late_only','y','nethit']:
   auc(tag,t,p,methods+['nextlevel','GateIn','SoftIn'])
  for sel,x in [('pre0',p[p.before==0]),('k2',p[p.k==2]),('flat',p[p.flat]),('unimproved',p[~p.now]),*p.groupby('bench')]:
   if len(x)==len(p):continue
   for t in ['end','now','y']:auc(tag+'_'+str(sel),t,x,base+['Peak'])
  # matched supply between a thresholded gate and methods using largest improvements
  for sel,x in [('all',p),('flat',p[p.flat])]:
   n=int(x.gate.sum())
   if not n:continue
   w=weights(x.sha.nunique()); ix=pd.factorize(x.sha)[0]
   for t in ['end','later','late_only','y']:
    for j,method in enumerate(['gate','PosIn','SoftIn','Peak','K0']):
     v=x[method].to_numpy(float); lim=np.sort(v)[-n]
     keep=(v>lim).astype(float)+(v==lim)*(n-sum(v>lim))/sum(v==lim)
     den=w@np.bincount(ix,keep)
     num=w@np.bincount(ix,keep*x[t].to_numpy())
     bs=np.divide(num,den,out=np.full(N,np.nan),where=den>0)
     mu=(keep*x[t]).sum()/n
     if not j:ref,rb=mu,bs
     add('precision_'+tag+'_'+sel,t,method,mu,bs,ref,rb,n=n,families=x.sha[keep>0].nunique(),population=len(x),rate=x[t].mean())
  for b,x in [('all',p),*p.groupby('bench')]:
   sources.append(dict(panel='supply',target=tag,bench=b,n=len(x),families=x.sha.nunique(),gate=x.gate.sum(),soft=(x.inSoft>0).sum(),positive=(x.inPositive>0).sum(),end=x.end.sum(),now=x.now.sum()))
 return d
def pairs(x,equal=False):
 rows=[]
 for sha,r in x.groupby('sha'):
  if r.y.nunique()<2:continue
  sc=r[methods].to_numpy(); Y=r.y.to_numpy();T=r['T'].to_numpy()
  win,loss=np.where((Y[:,None]>Y)&((T[:,None]==T) if equal else True))
  if len(win)==0:continue
  v=(1+np.sign(sc[win]-sc[loss]))/2
  # Expected AUROC of same transfers randomly reallocated within eligible prefix, ignoring Y.
  for j,m in enumerate(['Signed','Positive','Gate','Soft']):
   a=r['in'+m].to_numpy()
   null=[]
   for i,k in zip(win,loss):
    vals=a[T==T[i]] if equal else a
    t=(1+np.sign((sc[i,0]+vals[:,None])-(sc[k,0]+vals)))/2
    null.append(t[~np.eye(len(vals),dtype=bool)].mean())
   v=np.column_stack([v,null])
  names=methods+['mix'+k for k in base[1:]]
  for u,vv in enumerate(v):rows.append(dict(sha=sha,bench=r.iloc[0].bench,i=int(r.iloc[win[u]].rep),j=int(r.iloc[loss[u]].rep),**dict(zip(names,vv))))
 return pd.DataFrame(rows)
def k8():
 root=C/'commit_retest_20261215'
 x=read(root/'trajectory.csv.gz')
 logs={}
 for f in sorted((C/'longitudinal_audit_20261210/rows').glob('*.json')):
  q=json.loads(record(f).read_bytes())
  for r in q['records']:
   logs[q['uid'],r['rep'],r['depth']]=(q['family'],q['source'],q['prefix'],int(bool(q['choices'])),r['Y'],r['box'])
 meta=[logs[z.uid,z.rep,z.k] for z in x.itertuples()]
 x[['sha','bench','prefix','mc','y','bbox']]=pd.DataFrame(meta)
 assert len(x)==len(logs) and x.y.eq(x.Y).all() and x.sha.nunique()==152
 assert x[x.k==1].sig.eq(x[x.k==1].prefix).all()
 print(x.groupby(['bench','mc']).size())
 for col in ['raw','neutral']:
  field=col+'G0_body'
  x['pre']=x.groupby(['uid','rep'])[field].shift()
  x['post']=x[field]
  d=make(x[x.k>1])
  a=d[d.k==2].copy()
  assert len(a)==860 and a.groupby('uid').pre.nunique().max()==1
  a.to_csv(D/(col+'_first.csv'),index=False)
  for tag,sub in [('all',a),('two',a[a.nxt.notna()]),('sameT',a[a.nxt.notna()]),('three',a[a['T']>=4])]:
   p=pairs(sub,tag=='sameT')
   cols=methods+['mix'+k for k in base[1:]]
   p.to_csv(D/f'pairs_{col}_{tag}.csv',index=False)
   macro('K8_'+col,tag,p,cols,dict(population=len(sub),eligible=sub.sha.nunique()))
   for m in base[1:]:
    macro('alignment_'+col,tag+'_'+m,p,['mix'+m,m])
  cand=read(M/'locate_share_20261219/locate_metrics/candidate_pairs.csv')
  ans=read(M/'locate_share_20261219/locate_metrics/local_q4/pairs.csv')
  assert len(ans)==len(cand)==303
  am=a.set_index(['uid','rep'])
  for target,suf in [('uniform',''),('orig','_orig')]:
   rows=[]
   for r in ans.itertuples():
    c=cand.iloc[r.idx]
    assert c.uid==r.uid and [int(name.split('_')[1]) for name in (r.a,r.b)]==[c.rep1,c.rep2]
    h,l=[am.loc[r.uid,rep] for rep in [c.rep1,c.rep2]]
    assert h.bbox==json.loads(c.box1) and l.bbox==json.loads(c.box2) and c.prefix==h.prefix==l.prefix
    gap=getattr(r,'QA'+suf)-getattr(r,'QB'+suf)
    vals={m:np.sign(h[m]-l[m])*gap/2 for m in methods}
    rows.append(dict(sha=h.sha,bench=h.bench,gap=gap,**vals))
   p=pd.DataFrame(rows)
   macro('reader_gain_'+col,target,p,methods)
   ties=p.gap!=0
   print(col,target,'non-tied',ties.sum(),p[ties].sha.nunique())
   v=p[ties].copy();v[methods]=v[methods].div(v.gap.abs(),axis=0)+.5
   macro('reader_rank_'+col,target,v,methods)
if __name__=='__main__':
 f4();k8()
 pd.DataFrame(out).to_csv(D/'results.csv',index=False)
 pd.DataFrame(sources).to_csv(D/'sources.csv',index=False)
 (D/'inputs.json').write_text(json.dumps(inputs,indent=2))
