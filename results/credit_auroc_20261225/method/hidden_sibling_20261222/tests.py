import numpy as np
from analysis import prepare
def test_scores():
    rng=np.random.default_rng(20261222)
    g=dict(y=[1,1,1,0,0,0,0,0],box=[[1,1,8,8]]*8)
    x=dict(kernels={},length=[2]*8,avg_lp=rng.normal(size=8))
    for name in ['main','deep','color','request']:
        z=rng.normal(size=(8,6))
        z=z/np.linalg.norm(z,axis=1,keepdims=True)
        (x['kernels'] if name=='request' else g)[name]=z@z.T
    y,k,i,j,m=prepare(x,g)
    for t,(a,b) in enumerate(zip(i,j)):
        s=[l for l in range(8) if y[l] and l!=a]
        f=[l for l in range(8) if not y[l] and l!=b]
        d=(z[a]-z[b])@(z[s].mean(0)-z[f].mean(0))
        np.testing.assert_allclose(m['request'][t],d)
    assert np.all(m['iou']==0) and np.all(m['length']==0)

def test_head():
    import torch
    rng=torch.Generator().manual_seed(32)
    h=torch.randn(17,5,generator=rng,dtype=torch.double)
    w=torch.randn(21,5,generator=rng,dtype=torch.double,requires_grad=True)
    token=torch.randint(21,(17,),generator=rng)
    masked=(h@w.T)
    masked[:,3]-=100
    l=masked.log_softmax(1)[range(len(h)),token]
    e=torch.nn.functional.one_hot(token,21)-masked.softmax(1)
    m=torch.nn.functional.one_hot(torch.arange(len(h))%8,8).T.double()
    g=torch.stack([torch.autograd.grad((v*l).sum(),w,retain_graph=True)[0].flatten() for v in m])
    torch.testing.assert_close(g@g.T,m@((e@e.T)*(h@h.T))@m.T)
