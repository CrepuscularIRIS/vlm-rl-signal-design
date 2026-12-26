"""Offline, one question per call. Scores and token locations are separate inputs."""
from math import isfinite,fsum,sqrt
from statistics import median

def kappa_group(paths, floor=True):
    """Paths are root followed by post-crop scores. None means masked/missing."""
    diffs=[]
    for path in paths:
        if path is None or len(path)<2:
            diffs.append([])
            continue
        if not all(isfinite(v) and 0<=v<=1 for v in path):
            raise ValueError("invalid Gold")
        diffs.append([b-a for a,b in zip(path,path[1:])])
    tv=[fsum(map(abs,d)) for d in diffs]
    usable=[v for v,d in zip(tv,diffs) if d]
    tau=median(usable) if floor and usable else 0.
    result=[]
    for d,v in zip(diffs,tv):
        den=max(v,tau)
        k=[x/den if den else 0. for x in d]
        assert fsum(map(abs,k))<=1+1e-12
        assert abs(fsum(k)-(fsum(d)/den if den else 0))<1e-12
        result.append(k)
    return tau,result

def apply(base,kappa,masks,lam=.4):
    """Masks are pairs of (caption body indices, coordinate indices), one per request."""
    if not kappa:return list(base)
    out=list(base)
    written=set()
    for k,(cap,box) in zip(kappa,masks,strict=True):
        if not cap or not box:raise ValueError('empty field')
        for j in list(cap)+list(box):
            if j in written or not 0<=j<len(out):raise ValueError("invalid mask")
            written.add(j)
            out[j]+=lam*k
    return out
