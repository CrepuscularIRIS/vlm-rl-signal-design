import numpy as np
from analyze import win,scores,shuffle
from itertools import combinations
def test_exact():
 rng=np.random.default_rng(42)
 for m in range(2,7):
    y=np.array([1]*m+[0]*(8-m))
    X=rng.normal(size=(6,8,16));K=X@X.transpose(0,2,1)
    d,ii,jj=scores(y,K)
    for t,(i,j) in enumerate(zip(ii,jj)):
        ps=[k for k in range(8) if k!=i and y[k]]
        fs=[k for k in range(8) if k!=j and not y[k]]
        def s(r):return np.mean(K[:,r,ps],axis=1)-np.r_[np.mean(K[:-1,r,fs],axis=1),0.]
        np.testing.assert_allclose(d[:,t],s(i)-s(j))
    K[:,np.arange(8),np.arange(8)]=1e9
    np.testing.assert_allclose(d,scores(y,K)[0])
    ys=[np.isin(np.arange(8),p).astype(int) for p in combinations(range(8),m)]
    np.testing.assert_allclose(shuffle(y,K),[win(scores(v,K)[0][0]).mean() for v in ys])
def test_ties():
 y=np.asarray([1,1,0,0])
 assert (win(scores(y,np.ones((6,4,4)))[0])==.5).all()
