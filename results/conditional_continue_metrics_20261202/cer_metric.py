"""Conditional Evidence Recovery (CER), a reference-relative presentation metric.
No model access, no reward, exact rational geometry (no scoring threshold).
"""
from fractions import Fraction
from statistics import mean
from dataclasses import dataclass
from typing import Sequence, Mapping
import math

ZERO=Fraction(0);ONE=Fraction(1)

class UndefinedMetric(ValueError):
    """No positive reference gap, or whole-panel result not available."""

def _number(x):
    if isinstance(x,bool) or not isinstance(x,(int,float,Fraction)):
        raise ValueError(f'invalid numeric value {x!r}')
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite geometry')
    return Fraction(str(x))

def box4(b):
    if len(b)!=4:raise ValueError('box must contain four coordinates')
    x,y,u,v=map(_number,b)
    if not x<u or not y<v:raise ValueError(f'empty/inverted box {b!r}')
    return x,y,u,v

def size2(s):
    if len(s)!=2:raise ValueError('size must contain width and height')
    w,h=map(_number,s)
    if min(w,h)<=0:raise ValueError('nonpositive presentation size')
    return w,h

@dataclass(frozen=True)
class View:
    box: tuple
    density: Fraction
    @classmethod
    def from_geometry(cls,box,size):
        b=box4(box);w,h=size2(size)
        return cls(b,min(ONE,w/(b[2]-b[0]),h/(b[3]-b[1])))

def _within(box,root):
    if not(root[0]<=box[0]<box[2]<=root[2] and root[1]<=box[1]<box[3]<=root[3]):
        raise ValueError(f'geometry outside original image: {box}, {root}')

def _at(views,x,y):
    return max((v.density for v in views if v.box[0]<=x<v.box[2] and v.box[1]<=y<v.box[3]),default=ZERO)

def layout_progress(focus,initial,reference,executed):
    """Exact normalized gap closure trajectory for a single official layout.
    Includes t=0. Zero reference denominator is NA, not zero score.
    """
    f=box4(focus);initial=tuple(initial);reference=tuple(reference);executed=tuple(executed)
    if not initial or not reference:raise ValueError('initial/reference stack required')
    root=initial[0].box
    if reference[0]!=initial[0]:raise ValueError('overview mismatch')
    _within(f,root)
    for v in initial+reference+executed:_within(v.box,root)
    allv=initial+reference+executed
    xs=sorted({f[0],f[2],*(v.box[k] for v in allv for k in (0,2) if f[0]<v.box[k]<f[2])})
    ys=sorted({f[1],f[3],*(v.box[k] for v in allv for k in (1,3) if f[1]<v.box[k]<f[3])})
    den=ZERO;num=[ZERO]*(len(executed)+1)
    for l,r in zip(xs,xs[1:]):
        for b,t in zip(ys,ys[1:]):
            x,y=(l+r)/2,(b+t)/2;area=(r-l)*(t-b);d0=_at(initial,x,y);dh=_at(reference,x,y)
            den+=area*max(ZERO,dh-d0)
            dt=d0
            for j,v in enumerate(executed,1):
                dt=max(dt,_at((v,),x,y));num[j]+=area*max(ZERO,min(dt,dh)-d0)
    if den==0:raise UndefinedMetric('reference has no positive presentation gap')
    path=tuple(x/den for x in num)
    assert path[0]==0 and all(0<=x<=1 for x in path) and all(a<=b for a,b in zip(path,path[1:]))
    return path,den

def family_progress(layouts,initial,reference,executed):
    """Each frozen official layout gets equal weight, regardless of its area."""
    if not layouts:raise ValueError('no reference layout')
    paths=[];gaps=[]
    for layout in layouts:
        a,b=layout_progress(layout,initial,reference,executed);paths.append(a);gaps.append(b)
    return tuple(mean(x) for x in zip(*paths)),paths,gaps

def balanced_cer(blur,miss):
    """Equal mean over the two conditional states, equal families within state."""
    if not blur or not miss:raise UndefinedMetric('both state strata are required')
    if any(x<0 or x>1 for x in [*blur,*miss]):raise ValueError('invalid CER family score')
    return (mean(blur)+mean(miss))/2
