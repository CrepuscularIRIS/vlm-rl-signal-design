"""Post hoc. Test if extra samples predict independent B-H beyond original Y strata."""
from extra import y,h,b,s,d,loo,R
import numpy as np,json
def covar(x,v):
    n=x.shape[-2]
    return (x*(v-(v.sum(axis=-2,keepdims=True)-v)/(n-1))).mean(axis=(-2,-1))
out={}
for name in ['success','failure']:
    ix=y[:,0]==int(name=='success')
    results=out[name]={}
    n=int(ix.sum())
    for label,pred in [('B',b),('minus_H',-h),('BH',d)]:
        x=pred[ix].astype(float)
        t=loo(d[ix])
        # Recenter within each label and seed. Each family's validation is disjoint from its predictor.
        rng=np.random.default_rng(20261222)
        dist=[]
        for j in range(40):
            k=rng.integers(n,size=(500,n))
            dist.extend(covar(x[k],t[k]))
        results[label]=list(50*np.r_[covar(x,t),np.quantile(dist,[.025,.975])])
(R/'within.json').write_text(json.dumps(out,indent=2))
