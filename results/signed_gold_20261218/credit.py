"""Scalar reference, Python 3.10+. The training mask and the outcome+B0 base are supplied upstream."""
from math import fsum,sqrt,ulp,isfinite
from struct import pack,unpack

def f32(v):
    return unpack('f',pack('f',v))[0]

def windows(g,tau,variant='actual'):
    """No second difference. no_peak replaces the prior maximum by the previous state."""
    assert variant in ('actual','no_share','no_peak')
    assert all(0<=x<=1 for x in g)
    s=[b-a for a,b in zip(g,g[1:])]
    d=[0.]*len(s)
    for j in range(len(s)-1):
        m=g[j+2]-g[j]
        b=g[j+2]-(g[j+1] if variant=='no_peak' else max(g[:j+2]))
        if variant!='no_share' and abs(s[j])<=tau and b>tau and m>tau:
            d[j]=min(.25*m,.5*b)
    return s,d

def shift(s,d):
    return [v+d[i]-(d[i-1] if i else 0.) for i,v in enumerate(s)]

def fw(g,tau,n,base):
    """Apply to eligible mixed-group paths only. n contains the writable token counts."""
    s,d=windows(g,tau)
    e=[max(x,0.) for x in s]
    L=g[-1]-g[0]
    c=[L*x/fsum(e) if L>tau else 0. for x in shift(e,d)]
    center=fsum(v*m for v,m in zip(c,n))/sum(n)
    return [f32(base+abs(base)*(.1*(x-center))) for x in c]

def sg(group,variant='actual'):
    """group = (Gold path, tolerance, base advantage) for every eligible path of one prompt."""
    rs=[]; bases=[]
    for g,tau,base in group:
        r=shift(*windows(g,tau,variant))
        assert abs(fsum(r)-(g[-1]-g[0]))<1e-12
        rs.extend(r); bases.extend([base]*len(r))
    if not rs:return []
    mu=fsum(rs)/len(rs)
    sigma=sqrt(fsum((x-mu)**2 for x in rs)/len(rs))
    z=[0. if abs(x-mu)<=4*ulp(1.) else (x-mu)/(sigma+1e-6) for x in rs]
    return [f32(f32(a)+max(-5.,min(5.,v))) for a,v in zip(bases,z)]

if __name__=='__main__':
    paths=[([.5,.1],.01,.935),([.5,.9],.01,-.935)]+ [([.5,.5],.01,v) for v in (.935,-.935)*3]
    y=sg(paths)
    assert y[0]<0<y[1]
    assert sg([([.4,.4],.01,0.)])==[0.]
    assert sg([([.4,.4,.8],.01,0.)])!=[]
    assert all(v<0 for v in fw([.2,.5,.7],.01,[40,30],-.935))
    print('signed example', y[:2])
