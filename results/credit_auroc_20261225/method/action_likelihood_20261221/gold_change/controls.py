from compare import P,scores,evaluate
import numpy as np,pandas as pd
records=[]
def check(t,key,d,mode):
 ss=scores(d.pre,d.post)
 ss.update(box_sum=d.box_real*d.n_box,box_real=d.box_real,shorter=-d.n_box,lower_pre=-d.pre)
 ix,fam=pd.factorize(d.sha);m=len(fam)
 w=np.vstack([np.ones(m),np.random.default_rng(20261221).multinomial(m,np.full(m,1/m),10000)])
 y=d.cov90.to_numpy().astype(bool)
 p,n=ix[y],ix[~y]
 def same(a):return a[y,None]==a[None,~y]
 mask=same(d.bench.values)
 if mode=='uid':mask=same(d.uid.values)
 if mode=='pre':
  g=d.pre.to_numpy()
  mask&=np.abs(g[y,None]-g[None,~y])<=.05
 if mode=='length':mask&=same(d.n_box.values)
 ixp,ixn=np.where(mask)
 cross=mode!='uid'
 if cross:mask&=p[:,None]!=n[None,:]
 def agg(mat):
  if cross:
   h=np.bincount((p[:,None]*m+n[None,:]).ravel(),weights=(mat*mask).ravel(),minlength=m*m).reshape(m,m)
   return ((w@h)*w).sum(1)
  return w@np.bincount(p,weights=(mat*mask).sum(1),minlength=m)
 den=agg(1)
 for k,s in ss.items():
  a=s.to_numpy();num=agg(.5+.5*np.sign(a[y,None]-a[None,~y]))
  v=np.divide(num,den,out=np.full(len(w),np.nan),where=den>0)
  if k=='dp':base=v
  diff=v-base
  records.append([t,key,mode,k,int(mask.sum()),len(set(p[mask.any(1)])),len(set(n[mask.any(0)])),v[0],*np.nanquantile(v[1:],[.025,.975]),diff[0],*np.nanquantile(diff[1:],[.025,.975])])
for t in ['B','S']:
 d=pd.read_csv(P.parent/(t+'_rows.csv'),float_precision='round_trip')
 for mode in ['source','pre','length','uid']:check(t,'all',d,mode)
 for b,x in d.groupby('bench'):
  if x.cov90.sum():check(t,b,x,'source')
r=pd.DataFrame(records,columns='panel sample mode score pairs pos_fam neg_fam auc lo hi diff dlo dhi'.split())
r.to_csv(P/'controls.csv',index=False)
print(r.pivot(index=['panel','sample','mode','pos_fam','pairs'],columns='score',values='auc').round(3).to_string())
print(r.query('panel=="B" and sample=="all" and score=="dlogit"').round(3).to_string(index=False))
