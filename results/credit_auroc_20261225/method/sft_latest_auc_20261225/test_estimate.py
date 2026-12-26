import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
import estimate as E
r=np.random.default_rng(123)
for size in [8,21,220]:
 d=pd.DataFrame(dict(fam=np.arange(size)//2,target=np.arange(size)%2,score=r.integers(0,6,size),bench='a'))
 f,w=E.draw(d)['a'];a,b=E.family_auc(d,'score',True,(f,w))
 assert abs(a-roc_auc_score(d.target,d.score))<1e-12
 for j in range(30):
    if np.isfinite(b[j]):assert abs(b[j]-roc_auc_score(d.target,d.score,sample_weight=w[j,d.fam]))<1e-12
print('paired family weighting and ties OK')
