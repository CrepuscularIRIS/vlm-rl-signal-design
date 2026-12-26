import numpy as np,pandas as pd
def ci(d,y):
 _,idx=np.unique(d.family,return_inverse=True)
 num=np.bincount(idx,weights=np.asarray(y,dtype=float));den=np.bincount(idx)
 rng=np.random.default_rng(20261221)
 vals=[]
 for _ in range(20):
  a=rng.integers(len(num),size=(500,len(num)))
  vals.extend(num[a].sum(1)/den[a].sum(1))
 return np.mean(y),*np.quantile(vals,[.025,.975])
def cover(b,r):
 i,j=[max(0,min(b[k+2],r[k+2])-max(b[k],r[k])) for k in range(2)]
 return i*j/((r[2]-r[0])*(r[3]-r[1]))
