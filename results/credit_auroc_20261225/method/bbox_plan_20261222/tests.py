from analysis_ab import *
def test_candidate_references():
    rng=np.random.default_rng(7)
    z=rng.normal(size=(8,7));k=z@z.T
    y=np.array([0,0,1,1,1,0,0,0])
    m,i,j=margins(y,{'pre':k})
    for a,b,d in zip(i,j,m['pre']):
        left=[t for t in range(8) if t not in [a,b] and y[t]==1]
        right=[t for t in range(8) if t not in [a,b] and y[t]==0]
        assert np.isclose(d,(k[a]-k[b])[left].mean()-(k[a]-k[b])[right].mean())
def test_fold():
    rng=np.random.default_rng(11)
    fold_ids=np.repeat(np.arange(5),10)
    x=rng.normal(size=(50,3));w=rng.random(50)
    y=crossfit(x,fold_ids,w)
    x[1:10]*=-8
    assert crossfit(x,fold_ids,w)[0]==y[0]
def test_symmetry():
    rng=np.random.default_rng(11)
    x=rng.normal(size=(40,3))
    assert np.allclose(fit(x,np.ones(40)/40),-fit(-x,np.ones(40)/40))
    assert np.allclose(win(np.array([1.,-1,0.])),[1,0,.5])
def test_analytic_flat():
    y=np.array([0,0,1,1,0,1,0,1])
    d,i,j=margins(y,{'pre':np.ones((8,8))})
    assert (win(d['pre'])==.5).all()
def test_obvious_signal():
    y=np.array([0,0,1,1,0,1,0,1])
    d,i,j=margins(y,{'pre':(y[:,None]==y[None,:]).astype(float)})
    assert (win(d['pre'])==1).all()
