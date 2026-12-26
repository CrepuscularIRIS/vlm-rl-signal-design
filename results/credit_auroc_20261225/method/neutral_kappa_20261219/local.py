import pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import rankdata
from credit import kappa_group
S=Path('../gold_paths_20261219')
D=Path('../../ideaspark_run/condition-continue-credit/commit_retest_20261215')
b=pd.read_csv(S/'B16.csv.gz')
assert b.family.nunique()==b.uid.nunique()==152 and len(b)==1197
def read(s):return pd.read_csv(D/(s+'.csv')).set_index('uid')
f0,f1,n1=map(read,('D0_raw','D1_raw','D1_neutral'))
assert np.allclose(f1.F4,n1.loc[f1.index].F4)
rows=[];paths=[]
for u,a in b.groupby('uid'):
 r=dict(uid=u,kind=a.kind.iloc[0],family=a.family.iloc[0],N=len(a),delta=f1.at[u,'F4']-f0.at[u,'F4'])
 for prefix,ref in [('r',f1),('m',n1)]:
  vals=[[getattr(e,prefix+str(i)) for i in range(e.n+1)] for e in a.itertuples()]
  assert all(np.isclose(g[0],f0.at[u,'G0_body']) and np.isclose(g[1],ref.at[u,'G0_body']) for g in vals)
  tau,ks=kappa_group(vals)
  _,plain=kappa_group(vals,False)
  r[prefix+'tau']=tau
  for name,v in [('floor',np.mean([k[0] for k in ks])),('plain',np.mean([k[0] for k in plain])),('sign',np.sign(vals[0][1]-vals[0][0]))]:
   r[prefix+name]=v*r['delta']
  for e,k,j in zip(a.itertuples(),ks,plain,strict=True):
   paths.append(dict(uid=u,rep=e.rep,reader=prefix,n=e.n,tau=tau,k1=k[0],plain1=j[0],mass=sum(map(abs,k))))
 rows.append(r)
z=pd.DataFrame(rows)
z.to_csv('first.csv',index=False); pd.DataFrame(paths).to_csv('b16paths.csv',index=False)
out=[]
for name,sub in [('all',z),('G2',z[z.kind=='G2']),('G4',z[z.kind=='G4']),('complete',z[z.N==8])]:
 idx=np.random.default_rng(20261219).integers(len(sub),size=(10000,len(sub)))
 for k in ('floor','plain','sign'):
  x,y=[sub[v+k].values for v in 'rm'];v=y-x
  out.append([name,len(v),k,x.mean(),y.mean(),v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])])
o=pd.DataFrame(out,columns='panel families method raw neutral difference lo hi'.split())
print(o.round(5).to_string(index=False));o.to_csv('first_compare.csv',index=False)
t=pd.read_csv(S/'three_arm.csv').sort_values(['bench','uid','arm']).reset_index(drop=True)
s=pd.read_csv(S/'three_arm_steps.csv')
assert len(t)==96 and t.family.nunique()==32 and (t.groupby('uid').arm.nunique()==3).all()
assert t.groupby('bench').uid.nunique().eq(16).all()
for i,x in t.iterrows():
 a=s[(s.uid==x.uid)&(s.arm==x.arm)].sort_values('k')
 assert len(a)==x['T']+1 and list(a.k)==list(range(len(a)))
 for short,p in [('r','raw'),('m','neutral')]:
  g=a[p].values
  assert np.isclose(g[0],x.root) and np.isclose(g[-1],x[short+'last'])
  t.loc[i,short+'net']=sum(kappa_group([g],False)[1][0])
idx=((np.random.default_rng(20261219).integers(0,16,(5000,2,16))+np.array([0,16])[None,:,None]).reshape(-1,32,1)*3+np.arange(3)).reshape(-1,96)
idx=np.vstack([np.arange(96),idx])
def rho(a,b):
 x,y=[rankdata(t[k].values[idx],axis=1) for k in (a,b)]
 x-=x.mean(1)[:,None];y-=y.mean(1)[:,None]
 with np.errstate(invalid='ignore'):return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
results=[]
for f in ['Fraw','Fneutral']:
 for k in ['last','net']:
  x,y=rho('r'+k,f),rho('m'+k,f)
  results.append([f,k,x[0],y[0],y[0]-x[0],*np.nanquantile((y-x)[1:],[.025,.975]),np.isfinite(y-x).sum()-1])
z=pd.DataFrame(results,columns='endpoint method raw neutral difference lo hi valid'.split())
z.to_csv('terminal_compare.csv',index=False);print(z.round(4).to_string(index=False))
