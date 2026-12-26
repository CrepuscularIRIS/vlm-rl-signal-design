from panel import build
import pandas as pd,numpy as np
from scipy.stats import spearmanr
p,X,L=build()

src=pd.get_dummies(p.bench,dtype=float).values
blocks={'H':X,'L':L,'src':src}
for key in ['G','N','R','policyG']:blocks[key]=p[[key]].values
rng=np.random.default_rng(20261219)
def ridge(train,test,blocks,y,alpha=1):
 mu=y[train].mean()
 if not blocks:return np.full(len(test),mu)
 K=np.zeros((len(train),len(train)));kt=np.zeros((len(test),len(train)))
 for a in blocks:
  m=a[train].mean(0);d=a[train]-m;scale=(d*d).sum()/len(d)
  if scale>1e-14:
   K+=d@d.T/scale;kt+=(a[test]-m)@d.T/scale
 return mu+kt@np.linalg.solve(K+alpha*np.eye(len(train)),y[train]-mu)
def getindices(policy,mc):
 return p[(p.readout==policy)&(p.mc==mc)].sort_values('uid').index.values
def folds(train,test,feats,y):
 v=np.full(len(test),np.nan)
 for f in range(5):
  tr=train[p.fold.values[train]!=f];kk=p.fold.values[test]==f;te=test[kk]
  if not len(te):continue
  assert not set(p.family.values[tr])&set(p.family.values[te])
  v[kk]=ridge(tr,te,feats,y)
 assert np.isfinite(v).all()
 return v
