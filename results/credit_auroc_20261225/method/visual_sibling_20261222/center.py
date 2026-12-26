"""Post hoc: subtract centroid of the reference observations, then normalize."""
import json,numpy as np
from analyze import arrays,scores,win,base,boot
def central(y,K):
    d,i,j=scores(y,K)
    k=K[0]
    r=np.ones((len(i),len(k)))
    r[np.arange(len(i)),i]=r[np.arange(len(i)),j]=0
    r/=r.sum(1,keepdims=True)
    row=r@k
    adjusted=k[None,:,:]-row[:,:,None]-row[:,None,:]+(row*r).sum(1)[:,None,None]
    norm=np.sqrt(np.maximum(0.,np.diagonal(adjusted,axis1=1,axis2=2)))
    matrix=adjusted/np.maximum(1e-12,norm[:,:,None]*norm[:,None,:])
    good=(norm.min(1)>1e-6)
    contrast=(r*y)/(r@y)[:,None]-(r*(1-y))/(r@(1-y))[:,None]
    s=matrix[np.arange(len(i)),i]-matrix[np.arange(len(i)),j]
    centered=win((s*contrast).sum(-1)*good).mean()
    return [centered,centered-win(d[0]).mean(),centered-win(d[2]).mean()],int(sum(~good))
data=list(map(json.loads,open(base/'kernels.jsonl')))
out={}
for panel in ('im','sg'):
 f={};missing=0
 for g in data:
    if g['panel']!=panel or min(g['y'])<0:continue
    a,n=central(*arrays(g));f.setdefault(g['fam'],[]).append(a);missing+=n
 out[panel]=dict(no_support=missing,center_centerMinusMain_centerMinusIou=boot(np.array([np.mean(v,0) for v in f.values()])))
print(out)
(base/'center.json').write_text(json.dumps(out,indent=2))
