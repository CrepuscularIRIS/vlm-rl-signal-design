"""Monte Carlo, one frozen pre-action baseline on both branches."""
from math import fsum, sqrt, isfinite

def group(y,vs,excluded):
    assert len(vs)==len(y)==len(excluded)==8
    valid=[i for i in range(8) if not excluded[i]]
    if len(valid)<2 or len({y[i] for i in valid})<2:return None
    assert all(y[i] in (0,1) and 1<=len(vs[i])<=6 and all(isfinite(p) and 0<=p<=1 for p in vs[i]) for i in valid)
    root=vs[valid[0]][0]
    assert all(vs[i][0]==root for i in valid)
    m=fsum(y[i] for i in valid)/len(valid)
    sigma=sqrt(fsum((y[i]-m)**2 for i in valid)/(len(valid)-1))
    c=m-root
    h={i:[(y[i]-p-c)/(sigma+1e-6) for p in vs[i]] for i in valid}
    assert abs(fsum(a[0] for a in h.values()))<1e-8
    return h,c,sigma

def independent(y,vs,excluded,result):
    """Check normalized coefficients against an independent undiscounted TD sum."""
    import numpy as np
    if result is None:return 0.
    h,c,sigma=result
    assert set(h)=={i for i in range(8) if not excluded[i]}
    rows={}
    for i in h:
        delta=np.diff(np.array([*vs[i],y[i]],dtype='float64'))
        rows[i]=np.cumsum(delta[::-1])[::-1]
    center=np.mean([r[0] for r in rows.values()])
    s=np.std([y[i] for i in rows],ddof=1)
    err=max(abs(center-c),abs(sigma-s),max(np.max(np.abs((r-center)/(s+1e-6)-h[i])) for i,r in rows.items()))
    assert err<1.e-10,err
    return float(err)

def cell(phi,t,src):
    """Logging only. First crop has neither a prior transition nor a choice of source."""
    if t==0:return 'root'
    if src is None:return 'source_unavailable'
    direction='down' if phi[t]-phi[t-1]<-.05 else 'up' if phi[t]-phi[t-1]>.05 else 'flat'
    level='high' if phi[t]>=.8 else 'mid' if phi[t]>=.5 else 'low'
    if src=='original_image':idx=0
    elif src.startswith('observation_') and src[12:].isdigit():idx=int(src[12:])
    else:return 'source_unknown'
    if not 0<=idx<=t:return 'source_unknown'
    return '/'.join([direction,level,'latest' if idx==t else 'earlier'])
