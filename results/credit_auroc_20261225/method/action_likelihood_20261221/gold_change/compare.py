from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parent
tables=[]
def scores(a,b):
 assert ((a>0)&(a<1)&(b>0)&(b<1)).all(), (a.min(),a.max(),b.min(),b.max())
 return {'dp':b-a,'dlog':np.log(b)-np.log(a),'dlogit':np.log(b)-np.log(a)-np.log1p(-b)+np.log1p(-a),'brier':(b-a)*(2-a-b)}
def evaluate(panel,scope,d,ss):
 d=d.reset_index(drop=True)
 assert not d.duplicated(['uid','rep','k']).any()
 ix,vals=pd.factorize(d.sha);m=len(vals)
 w=np.vstack([np.ones(m),np.random.default_rng(20261221).multinomial(m,np.full(m,1/m),10000)])
 for label in ['touch','shift','cov90','y']:
  y=d[label].values.astype(bool)
  if not 0<y.sum()<len(y):continue
  p,n=ix[y],ix[~y]
  ids=(p[:,None]*m+n[None,:]).ravel()
  den=(w@np.bincount(p,minlength=m))*(w@np.bincount(n,minlength=m))
  for name,s in ss.items():
   v=np.asarray(s)
   assert len(v)==len(y) and np.isfinite(v).all()
   pairs=.5+.5*np.sign(v[y,None]-v[None,~y])
   mat=np.bincount(ids,weights=pairs.ravel(),minlength=m*m).reshape(m,m)
   num=((w@mat)*w).sum(1)
   z=np.divide(num,den,out=np.full(len(w),np.nan),where=den>0)
   assert abs(roc_auc_score(y,v)-z[0])<1e-12
   if name=='dp':base=z
   diff=z-base
   tables.append([panel,scope,label,name,len(d),sum(y),m,z[0],*np.nanquantile(z[1:],[.025,.975]),diff[0],*np.nanquantile(diff[1:],[.025,.975]),np.isfinite(z[1:]).sum()])
if __name__=='__main__':
 for t in 'BS':
  d=pd.read_csv(P.parent/(t+'_rows.csv'),float_precision='round_trip')
  for key,x in [('all',d),('never',d.query('never==1')),('touched_before',d.query('never==0'))]:
   vals=scores(x.pre,x.post)
   vals.update(pre=x.pre,post=x.post,abs_dp=abs(x.post-x.pre),box_real=x.box_real,box_sum=x.box_real*x.n_box,box_diff=x.box,box_sum_diff=x.box*x.n_box)
   evaluate(t,key,x,vals)
  z=d[['uid','rep','k','pre','post']].copy()
  z.k+=1
  p=d.merge(z.rename(columns=dict(pre='prev',post='check')),on=['uid','rep','k'],validate='1:1')
  assert (p.pre==p.check).all()
  suf=lambda alias,a,b:{alias+'_'+k:v for k,v in scores(a,b).items()}
  evaluate(t,'adjacent',p,{**scores(p.pre,p.post),**suf('prior',p.prev,p.pre),**suf('two',p.prev,p.post)})
  if t=='S':
   h=pd.read_csv(P.parents[2]/'ideaspark_run/condition-continue-credit/commit_retest_20261215/trajectory.csv.gz')
   h=h.sort_values(['uid','rep','k'])
   h['mpre']=h.groupby(['uid','rep']).neutralG0_body.shift()
   x=d.merge(h[['uid','rep','k','mpre','neutralG0_body']],on=['uid','rep','k'],validate='1:1')
   assert np.allclose(x.neutral,x.neutralG0_body-x.mpre)
   evaluate(t,'archive',x,{**scores(x.oldpre,x.oldpost),**suf('prior',x.earlier,x.oldpre),**suf('two',x.earlier,x.oldpost),**suf('neutral',x.mpre,x.neutralG0_body)})
 a=pd.DataFrame(tables,columns='panel scope label score n pos families auc lo hi diff dlo dhi valid'.split())
 a.to_csv(P/'auc.csv',index=False)
 for (t,s),g in a.groupby(['panel','scope'],sort=False):
  print(t,s,g.n.iloc[0],g.families.iloc[0])
  print(g.pivot(index='score',columns='label',values='auc').round(3).to_string())
 print('total',len(a))
