"""Read-only. Use on a frozen SG16 H1 before the Step 2 action, conditional on N>0."""
from pathlib import Path
import numpy as np
from scipy.special import softmax, expit

def predict(hidden):
    h=np.asarray(hidden,dtype=np.float64)
    if h.ndim==0 or h.shape[-1]!=2560 or not np.isfinite(h).all():
        raise ValueError("expected finite [...,2560] H1")
    with np.load(Path(__file__).with_name('heads.npz'),allow_pickle=False) as w:
        def apply(name):
            p=w[name]
            return h@p[...,1:].T+p[...,0]
        f=expit(apply('F'))
        n=softmax(apply('N'),axis=-1)
        pos=softmax(apply('pos'),axis=-1)*f[...,None]
        neg=softmax(apply('neg'),axis=-1)*(1-f[...,None])
        return dict(F=f,by_k=pos.cumsum(-1),success_at=pos,failure_at=neg,
                    long_success=pos[...,2:].sum(-1),long_failure=neg[...,2:].sum(-1),
                    length_only=n,horizon=np.clip(apply('horizon'),1,4),
                    given_long=expit(apply('given_long')))

def gold_readout(gold,mc,logits,temperature,expected_crops):
    """Separate diagnostic regressions, not a joint law. Gold requires a reference.
    logits order: locate, re_examine, fallback, commit, abstain. Unscaled.
    """
    z=np.asarray(logits,dtype=float)
    if not z.ndim or z.shape[-1]!=5 or not np.isfinite(z).all():
        raise ValueError('need five finite logits')
    g,m,t,r=[np.broadcast_to(np.asarray(x,float),z.shape[:-1])
             for x in (gold,mc,temperature,expected_crops)]
    if not (np.isfinite([g,m,t,r]).all() and np.isin(m,[0,1]).all() and
            ((g>=0)&(g<=1)&(t>0)&(r>=1)&(r<=4)).all()):
        raise ValueError('invalid G, item type, temperature or expected crops')
    x=np.concatenate([g[...,None],m[...,None],z-z.mean(-1,keepdims=True),
                      softmax(z/t[...,None],axis=-1),r[...,None]],axis=-1)
    with np.load(Path(__file__).with_name('extra.npz'),allow_pickle=False) as params:
        def read(name):
            w=params[name]
            return expit(x[...,:len(w)-1]@w[1:]+w[0])
        return dict(F=read('Y_GLR'),F_GL=read('Y_GL'),long_failure=read('long_failure_GLR'),
                    long_success=read('long_success_GLR'),gap_G=read('Y_G')-read('stop_G'))
