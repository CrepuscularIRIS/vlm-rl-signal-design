"""Synthetic scalar examples for LOG_DELAY.zh.md. No trajectory data, no training."""
from math import exp, log, fsum, isclose
from random import Random

def credit(p, tau, k, rho=.25, measure="log"):
    assert p and all(0 < x <= 1 for x in p) and k>=0 and measure in ("prob","log")
    s=[(log(b)-log(a) if measure=="log" else b-a) for a,b in zip(p,p[1:])]
    r=s.copy()
    budget=0
    for j in range(2,len(p)):
        u=p[j]-p[j-1]
        w=p[j]-p[j-2]
        if k==0 or abs(p[j-1]-p[j-2])>tau or u<=tau or w<=tau:
            continue
        q=min(rho*w/u,.5)
        a=q*s[j-1]
        length=1
        for m in range(2,min(k,j-1)+1):
            h=p[j-m-1:j]
            if max(h)-min(h)>tau or p[j]-h[0]<=tau:
                break
            length=m
        budget+=a
        r[j-1]-=a
        for t in range(j-length,j):
            r[t-1]+=a/length
    assert isclose(fsum(r),fsum(s),abs_tol=1e-12)
    return r,budget

if __name__=="__main__":
    band=.06209738914294238
    for p in [[.8,.2,.2,.2,.6],[.8,.2,.2,.2,.6,.15],[.3,.1,.8],[.1,.1],[.2]]:
        print(p,[[round(v,5) for v in credit(p,band,k)[0]] for k in [0,1,2]])
    rng=Random(51)
    for _ in range(1000):
        p=[rng.uniform(.01,.95)]
        for j in range(rng.randrange(6)):
            p.append(min(.999,max(.001,p[-1]+rng.choice([0,.01,-.03,.3,-.25]))))
        for tau in [band,.01]:
            for m in ["prob","log"]:
                a,u=credit(p,tau,1,measure=m)
                for k in [2,4]:
                    b,v=credit(p,tau,k,measure=m)
                    assert u==v
                    if len(p)<4:assert a==b
    print("OK")
