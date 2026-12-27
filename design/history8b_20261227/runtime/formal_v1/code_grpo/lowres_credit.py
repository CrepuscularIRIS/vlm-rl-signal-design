"""K=1 evidence credit on an already rolled-out path. No decoding or optimization."""
import math

from math import isfinite
from PIL import Image

TAU = {"G2": 0.06209738914294238, "G4": 0.01}


def lowres(image):
    """Match action_gate_probe_20261225_v1/action_gate.py:degrade."""
    size = tuple(max(2, round(n / 16)) for n in image.size)
    return image.resize(size, Image.Resampling.BOX).resize(
        image.size, Image.Resampling.BILINEAR
    )


def _valid(values):
    if not all(isfinite(x) and 0 <= x <= 1 for x in values):
        raise ValueError(
            "Gold needs a finite probability, including exp(mean logp) for G4"
        )


def value(now, hd, ld):
    _valid((now, hd, ld))
    return max(0.0, hd - max(now, ld))


def candidates(p, kind):
    _valid(p)
    if not 3 <= len(p) <= 6:
        raise ValueError("invalid trace length")
    tau = TAU[kind]
    return [
        j
        for j in range(1, len(p) - 1)
        if abs(p[j] - p[j - 1]) <= tau and p[j + 1] > max(p[j], p[j - 1]) + tau
    ]


def attach(rows, requests, reader):
    """Re-use precisely the HD prefix and scoring backend. No future tokens."""
    targets = []
    for row in rows:
        if row["status"] != "ready":
            continue
        hits = candidates(row["gold"], row["kind"])
        if hits:
            t = hits[0] + 1
            targets.append((row, t, requests[row["_slots"][t]]))
        del row["_slots"]
    targets.sort(key=lambda a: len(a[2][0]), reverse=True)
    for start in range(0, len(targets), 32):
        part = targets[start : start + 32]
        jobs = []
        for row, t, (ids, grid, images, k, target, cap) in part:
            assert (
                k == t
                and len(grid) == len(images) == t + 1
                and target["group"] == row["kind"]
            )
            jobs.append((ids, grid, [*images[:-1], lowres(images[-1])], k, target, cap))
        for (row, t, _), result in zip(part, reader(jobs), strict=True):
            if result is None:
                raise ArithmeticError("missing low resolution Gold")
            ld = float(result[0])
            _valid([ld])
            row["lowres"] = {"second": t, "ld": ld}
    return len(targets)


def allocate(p, kind, lengths, rho, ld):
    if rho not in (0.0, 0.25) or len(lengths) + 1 != len(p) or min(lengths) <= 0:
        raise ValueError("invalid allocation")
    hits = candidates(p, kind)
    if bool(hits) != (ld is not None):
        raise ValueError("LD must exist exactly on selected pairs")
    out = [0.0] * len(lengths)
    if hits:
        j = hits[0]
        v = value(p[j], p[j + 1], ld)
        out[j - 1] = rho * v
        out[j] = (1 - rho) * v
    return hits, out


def read_history(rows, requests, reader):
    """After current-LD, blur exactly one earlier crop per request at both endpoints."""
    jobs = []
    for row in rows:
        ld = row.get("lowres")
        if not ld:
            continue
        j = ld["second"]
        if value(row["gold"][j-1], row["gold"][j], ld["ld"]) <= 0:
            continue
        ld["hist_log"] = [[None,None] for _ in range(1,j)]
        for i in range(1,j):
            for side, cut in enumerate([j-1,j]):
                src = requests[row["indices_hd"][cut]]
                jobs.append((src, ld["hist_log"][i-1], side, i))
    jobs.sort(key=lambda item:len(item[0][0]), reverse=True)
    for start in range(0,len(jobs),32):
        block=jobs[start:start+32]
        batch=[]
        for (ids,grid,images,k,target,cap),_,side,i in block:
            assert 1<=i<=k-side and len(images)==len(grid)==k+1
            im=list(images)
            im[i]=lowres(im[i])
            batch.append((ids,grid,im,k,target,cap))
        for (_,pair,side,i), z in zip(block,reader(batch),strict=True):
            if z is None:
                raise ArithmeticError("missing history score")
            p, logp = z
            _valid([p])
            if not (isfinite(logp) and logp<=0 and math.isclose(math.exp(logp),p,rel_tol=1e-12,abs_tol=1e-300)):
                raise ArithmeticError("inconsistent history log probability")
            assert pair[side] is None
            pair[side]=float(logp)
    return len(jobs)


def route(gold, loggold, ld, lengths, stock, ceiling):
    """Return increments per token. All action numbers in the ledger are one-based."""
    if ceiling not in (0.,.25):
        raise ValueError("unknown arm")
    j=ld["second"]
    v=value(gold[j-1],gold[j],ld["ld"])
    hist=ld.get("hist_log",[])
    assert len(hist)==(j-1 if v>0 and ceiling else 0)
    peak=ratio=dp=0.
    top=0
    for i,(prev,now) in enumerate(hist,1):
        assert all(isfinite(z) and z<=0 for z in (prev,now))
        l=loggold[j]-now-max(0.,loggold[j-1]-prev)
        if l>0 and l>=peak:
            peak,top=l,i
    if top:
        dp=-gold[j]*math.expm1(-peak)
        ratio=ceiling*min(1.,dp/v)
    a=.30*abs(stock)*min(1.,v/.07)
    mass=lengths[j-1]*a
    inc=[0.]*len(lengths)
    inc[j-1]=(1.-ratio)*a
    if ratio:
        inc[top-1]=ratio*mass/lengths[top-1]
    assert max(inc)<=.30*abs(stock) and min(inc)>=0.
    assert math.isclose(math.fsum(x*n for x,n in zip(inc,lengths,strict=True)),mass,abs_tol=1e-12)
    return inc,dict(receiver=top,peak=peak,prob_increment=dp,actual_rho=ratio if mass else 0.,
                    proposed_rho=ratio,requested_mass=mass,value=v,weight=min(1.,v/.07))
