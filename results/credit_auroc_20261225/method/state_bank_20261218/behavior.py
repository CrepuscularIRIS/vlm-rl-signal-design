"""Behavior features from five full-vocabulary log probabilities, prior to temperature."""
import numpy as np
from scipy.special import softmax,logsumexp,xlogy
WORDS=('locate','re_examine','fallback','commit','abstain')
def behavior(lp,temp,gold,previous=None):
    if not (np.isfinite(temp) and temp>0 and 0<=gold<=1):
        raise ValueError('temperature or gold')
    def parts(raw):
        x=np.asarray(raw,float)
        if x.shape!=(5,) or not np.all(np.isfinite(x)) or logsumexp(x)>1e-4:
            raise ValueError('five raw full-vocabulary log probabilities required')
        a=x/temp
        p=softmax(a)
        return a,p,float(logsumexp(a[3:])-logsumexp(a[:3])),float(p[3:].sum())
    a,p,m,s=parts(lp)
    c=float(p[:3].sum())
    old=parts(previous) if previous is not None else None
    return dict(lp=list(lp),lp0=None if old is None else list(previous),p=p.tolist(),
          mass=float(np.exp(lp).sum()),within_continue=softmax(a[:3]).tolist(),
          p_stop=s,p_continue=c,margin=m,
          delta_margin=m-old[2] if old else None,delta_stop=s-old[3] if old else None,
          entropy=float(-xlogy(s,s)-xlogy(c,c)),action_entropy=float(-xlogy(p,p).sum()),
          saturation=max(c,s),gold_minus_stop=gold-s,gold_continue=gold*c,low_gold_stop=(1-gold)*s)
