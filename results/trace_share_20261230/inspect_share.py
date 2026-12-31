"""CPU-only sensitivity check. Does not estimate training doses or fit thresholds."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

a = pd.read_csv(Path(__file__).resolve().parent.parent / 'immediate_delay_20261230/delay.csv',
                float_precision='round_trip')
assert len(a) == 182 and a.family.nunique() == 37 and (a.g1 == a.gold_now).all()
def mean(prefix):
    return a[[prefix + str(i) for i in range(1,5)]].mean(axis=1).to_numpy()
y = (mean('real') - mean('swap')) > 0
assert sum(y) == 121
I = (a.g2-np.maximum(a.g1, a.m2)).clip(lower=0).to_numpy()
D = np.log((.1-a.lp_now)/(.1-a.lp_std)).to_numpy()
s = -np.expm1(-np.maximum(D,0))
assert np.allclose(s, np.maximum(0,(a.lp_std-a.lp_now)/(.1-a.lp_now)))
assert np.isclose(roc_auc_score(y,D), .7497629047554532)
w = np.minimum(I/.07,1)
print('Positive medians I and D', np.median(I[I>0]),np.median(D[D>0]))
for mask in [I>=0, I>0]:
    print('N, families, positives, D>0',mask.sum(),a.family[mask].nunique(), sum(y[mask]),sum(D[mask]>0))
    for key,x in [('raw D',D),('sign',D>0),('continuous',s)]:
        print(key,'AUROC',roc_auc_score(y[mask],x[mask]))
# Equal |A| and equal lengths, no additional selection. Bootstrap image families together.
fam, inv = np.unique(a.family, return_inverse=True)
rng = np.random.default_rng(20261230)
boot = rng.multinomial(len(fam), np.ones(len(fam))/len(fam), size=5000)[:,inv]
boot = np.vstack([np.ones(len(a)),boot])
def share(v):
    return (boot@(v*y))/(boot@v)
fixed = share(w)
for key,p in [('fixed',np.full(len(a),.25)),('sign',.25*(D>0)),('continuous',.25*s)]:
    front=w*p
    assert np.allclose(front+w*(1-p),w) and np.all(p <= .25)
    h=share(front)
    print(key,'N',sum(front>0),'front/all',front.sum()/w.sum(),'positive share',h[0],
          'vs fixed 95%',np.quantile((h-fixed)[1:],[.025,.975]))
