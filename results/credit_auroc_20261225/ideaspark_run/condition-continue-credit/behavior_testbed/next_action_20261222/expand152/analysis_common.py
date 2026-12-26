from preflight import D,panel
import numpy as np,csv,json
def save_rows(name,rows):
    with (D/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def estimate(arms,fields,ids=None):
    ids=range(len(panel)) if ids is None else ids
    names=list(arms)
    x=np.array([[[float(a[i][k]) for k in fields] for a in arms.values()]for i in ids])
    source=np.array([panel[i]['source'] for i in ids])
    rng=np.random.default_rng(20261222)
    means=[];draws=np.zeros((10000,len(names),len(fields)))
    by={}
    for key in sorted(set(source)):
        v=x[source==key];n=len(v)
        w=rng.multinomial(n,np.ones(n)/n,size=len(draws))
        draws+=(w@v.reshape(n,-1)).reshape(draws.shape)/n
        means.append(v.mean(axis=0))
        by[key]={name:dict(zip(fields,a))for name,a in zip(names,means[-1])}
    draws/=len(by)
    avg=np.mean(means,axis=0)
    def bounds(a,d):
        lo,hi=np.quantile(d,[.025,.975],axis=0)
        return {k:[m,l,h] for k,m,l,h in zip(fields,a,lo,hi)}
    out={name:bounds(avg[i],draws[:,i])for i,name in enumerate(names)}
    ia,ib=names.index('a51'),names.index('b51')
    out['b_minus_a']=bounds(avg[ib]-avg[ia],draws[:,ib]-draws[:,ia])
    return dict(families=len(x),macro=out,sources=by)
