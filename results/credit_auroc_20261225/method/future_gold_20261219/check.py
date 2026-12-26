from prepare import prepare,D,np,Counter
from sklearn.model_selection import GroupKFold
import pandas as pd
r,X=prepare()
p=pd.DataFrame(r);m=pd.read_csv(D/'metrics.csv');pred=pd.read_csv(D/'predictions.csv')
z=np.load(D/'probe.npz')
def auc(y,v):
 y=np.array(y,bool)
 a,b=np.asarray(v)[y],np.asarray(v)[~y]
 if not len(a) or not len(b):return np.nan
 return ((a[:,None]>b)+.5*(a[:,None]==b)).mean()
def otherfit(indices,test):
 # independently centered weighted linear dual, no intercept regularization
 cnt=Counter(p.fam[indices]); w=np.array([1/cnt[f] for f in p.fam[indices]])
 wsum=w.sum();wt=w/wsum;target=p.t.values[indices]
 K=np.zeros((len(indices),len(indices)));Kt=np.zeros((len(test),len(indices)))
 for name in ['G','H']:
  x=X[name][indices];mu=wt@x;std=np.sqrt(wt@((x-mu)**2))
  std[std<1e-13]=1
  xx=(x-mu)/std;sc=np.sqrt(wt@(xx**2).sum(1))
  K+=xx@xx.T/sc**2;Kt+=((X[name][test]-mu)/std)@xx.T/sc**2
 return (wt@target+Kt@np.linalg.solve(K+np.diag(1/w),target-wt@target)).clip(0,1)
for name,q in pred.groupby('set'):
 k,step=name.split('_');t=int(step)
 jj=np.flatnonzero((p.kind==k)&(p.step==t))
 ii=np.flatnonzero((p.kind==k)&(p.step<t)&~p.fam.isin(p.fam[jj]))
 assert not set(p.fam[ii])&set(p.fam[jj])
 assert np.array_equal(p.uid[jj],q.uid) and np.array_equal(p.slot[jj],q.slot)
 fit=otherfit(ii,jj)
 print(name,'max GH error',np.max(abs(fit-q.GH)))
 assert np.allclose(fit,q.GH,atol=1e-7)
 for n in ['G','H','A','GH','GHA','calG']:
  if n!='G':
   coef=z[name+'_'+n]
   v=(np.column_stack([X[k][jj] for k in ('G' if n=='calG' else n)])@coef[1:]+coef[0]).clip(0,1)
   assert np.allclose(v,q[n])
  for target,y in [('high70',q.t>=.7),('high50',q.t>=.5),('Y',q.Y)]:
   val=m.query('set==@name and target==@target and model==@n and metric=="auc"').value.item()
   assert abs(auc(y,q[n])-val)<1e-9
print('54 AUC values verified')
res=[]
for kind in ('G2','G4'):
 ix=np.flatnonzero((p.kind==kind)&(p.step<17))
 gh=np.full(len(ix),np.nan)
 for fold,(i,j) in enumerate(GroupKFold(5).split(ix,groups=p.fam[ix])):
  assert not set(p.fam[ix[i]])&set(p.fam[ix[j]])
  gh[j]=otherfit(ix[i],ix[j])
  res.extend(dict(kind=kind,fold=fold,uid=p.uid[t],family=p.fam[t],slot=p.slot[t],G=p.g[t],GH=gh[v],GT=p.t[t],Y=p.Y[t]) for v,t in zip(j,ix[j]))
 assert np.isfinite(gh).all()
 for f in [0,1,2,3,4,'all','lowG']:
  df=pd.DataFrame(res).query('kind==@kind')
  if f=='lowG':df=df[df.G<.5]
  elif f!='all':df=df[df.fold==f]
  print(kind,f,len(df),df.family.nunique(),*[round(auc(y,df[s]),4) for y in (df.GT>=.7,df.Y) for s in ('G','GH')])
pd.DataFrame(res).to_csv(D/'oof.csv',index=False)
