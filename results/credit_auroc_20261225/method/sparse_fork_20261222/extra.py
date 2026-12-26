"""Post-hoc paired comparisons against the original label. No further sampling."""
from analysis import *
from collections import defaultdict
p=list(csv.DictReader(open(R/'pairs.csv')))
y,h,b=[np.array([[int(t) for t in r[m]] for r in p]) for m in ['old','H','B']]
s=2*y-1;d=b-h
out={}
for name,ix in [('all',np.ones(len(y),bool)),('success',y[:,0]==1),('failure',y[:,0]==0)]:
    g=50*s*loo(d)
    one=50*(y-h)*loo(d)
    two=50*d*loo(d)
    a=50*s*abs(d)*loo(d)
    v=out[name]={'n':int(ix.sum()),'B_mean':float(b[ix].mean()),'H_mean':float(h[ix].mean()),
        'B_minus_H':ci(d[ix].mean(1)*100),'Y_policy':ci(g[ix].mean(1)),
        'one_minus_Y':ci((one-g)[ix].mean(1)),'two_minus_Y':ci((two-g)[ix].mean(1)),
        'two_minus_active_Y':ci((two-a)[ix].mean(1))}
    for k,mask in [('agree',d*s>0),('reverse',d*s<0),('silent',d==0)]:
        kx=ix[:,None]&mask
        v[k]=dict(count=int(kx.sum()),families=int(kx.any(1).sum()),
          supports_old=int((g[kx]>0).sum()),against_old=int((g[kx]<0).sum()),tie=int((g[kx]==0).sum()))
print(json.dumps(out,indent=1))
(R/'extra.json').write_text(json.dumps(out,indent=2))
