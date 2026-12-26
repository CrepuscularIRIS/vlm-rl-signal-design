"""Scalar reference for a discussion, with synthetic checks only. No model or data I/O."""
from math import exp, fsum, isclose, isfinite, log, sqrt, ulp
from random import Random

TAU = {"G2": 0.06209738914294238, "G4": 0.01}


def uncentered(pool):
    """Pool all valid native increments for one question once, as in uncentered K0."""
    if not pool or min(pool) == max(pool):
        return [0.] * len(pool)
    mu = fsum(pool) / len(pool)
    scale = sqrt(fsum((s - mu)**2 for s in pool) / len(pool)) + 1e-6
    return [0. if abs(s) <= 4 * ulp(1.) else max(-5., min(5., s / scale)) for s in pool]


def redistribute(g, z, n, kind="G2", rho=.25):
    """One aligned path. g: probability scale, z: already scaled process, n: mask counts.
    Return process coefficients and signed mass sent backward (index 0 sends nothing).
    Base advantage is never transferred. All reads come from the same frozen inputs.
    """
    if not (len(g) == len(z)+1 == len(n)+1 and kind in TAU and 0 <= rho <= .5):
        raise ValueError("invalid path or share")
    if not (all(0 <= x <= 1 for x in g) and all(isfinite(x) and abs(x) <= 5 for x in z)
            and all(isinstance(k, int) and k > 0 for k in n)):
        raise ValueError("invalid probability, coefficient or mask count")
    tau = TAU[kind]
    d = [0.] * (len(z)+1)
    for j in range(1, len(z)):
        if abs(g[j]-g[j-1]) <= tau and g[j+1]-max(g[j],g[j-1]) > tau:
            d[j] = rho * min(n[j-1], n[j]) * max(0., z[j]-abs(z[j-1]))
    u = [v + (d[j+1]-d[j])/n[j] for j,v in enumerate(z)]
    return u, d[:-1]


def group(paths, kind, rho=.25):
    """paths contains (native Phi including root, mask lengths) for aligned, readable rows.
    Feed native log scores directly for G4. Never take a log of a rounded probability.
    Empty paths can be represented with just the root. Omit unaligned rows from this call.
    """
    pool = [b-a for h,_ in paths for a,b in zip(h,h[1:])]
    z = uncentered(pool)
    pos = 0
    result = []
    for phi, n in paths:
        if len(phi) != 1+len(n) or not all(isfinite(x) for x in phi):
            raise ValueError("unaligned path")
        g = list(phi) if kind == "G2" else [exp(x) for x in phi]
        v = z[pos:pos+len(n)]
        u,d = redistribute(g, v, n, kind, rho)
        result.append((v,u,d))
        pos += len(n)
    return result


def check():
    examples = [
        ("locate", [.2,.2,.8], [0.,2.], [40,40], [.5,1.5]),
        ("unequal", [.2,.2,.8], [0.,2.], [40,80], [.5,1.75]),
        ("recover", [.8,.2,.2,.7], [-2.4,0.,2.], [40]*3, [-2.4,.5,1.5]),
        ("correct error", [.8,.2,.7], [-2.4,2.], [40]*2, [-2.4,2.]),
        ("repeat", [.2,.8,.8,.8], [2.,0.,0.], [40]*3, [2.,0.,0.]),
        ("deteriorate", [.2,.8,.2], [2.,-2.], [40]*2, [2.,-2.]),
        ("small dip", [.3,.28,.48], [-.1,1.], [40,40], [.125,.775]),
        ("flat no future", [.3,.3], [0.], [40], [0.]),
        ("no crop", [.3], [], [], []),
    ]
    for title,g,z,n,expected in examples:
        u,d = redistribute(g,z,n)
        assert all(isclose(x,y,abs_tol=1e-12) for x,y in zip(u,expected,strict=True))
        print(title, z, '->',u)
    assert uncentered([]) == [] and uncentered([.1]*4) == [0.]*4
    rng=Random(20261221)
    for kind in TAU:
        for _ in range(500):
            root=rng.random()
            paths=[]
            for i in range(8):
                n=[rng.randint(1,180) for j in range(rng.randrange(6))]
                h=[root]
                for j in n:
                    h.append(rng.choice([rng.random(),h[-1],max(1e-9,h[-1]-.005)]))
                paths.append((h if kind=='G2' else [log(x) for x in h],n))
            for (_,n),(z,u,d),(v,w,_) in zip(paths,group(paths,kind),group(paths,kind,0.),strict=True):
                assert z == v == w
                assert all(abs(x)<=5+1e-12 for x in u)
                assert isclose(fsum(k*x for k,x in zip(n,z)),fsum(k*x for k,x in zip(n,u)),abs_tol=1e-9)
                assert fsum(k*abs(x) for k,x in zip(n,u))<=fsum(k*abs(x) for k,x in zip(n,z))+1e-9
                if len(z)<=1: assert z==u
                for j,x in enumerate(d):
                    if x>0:
                        assert j>0 and not d[j-1] and u[j] >= u[j-1] and u[j] >= .75*z[j]-1e-12
                    elif j+1==len(d) or d[j+1]==0: assert u[j]==z[j]
    print("OK: 9 examples and 1000 synthetic G8 groups, no model calls")


if __name__ == "__main__":
    check()
