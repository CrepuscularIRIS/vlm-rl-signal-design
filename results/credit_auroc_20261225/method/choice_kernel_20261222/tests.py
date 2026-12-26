from kernels import gram,cosine
import torch
import pytest
@pytest.mark.parametrize('use_float',[False,True])
def test_all(use_float):
    rng=torch.Generator().manual_seed(20261222)
    h=torch.randn((76,9),generator=rng,dtype=torch.float64)
    y=torch.randint(11,(76,),generator=rng)
    w=torch.nn.functional.one_hot(torch.arange(76)%16,16).T.reshape(8,2,-1).double()
    fields=torch.stack((w[:,0],w[:,1],w.sum(1)))
    a=torch.randn(11,9,generator=rng,dtype=h.dtype,requires_grad=True)
    logp=(h@a.T).log_softmax(1)
    p=logp.exp()
    x=torch.nn.functional.one_hot(y,11).double()
    got=gram(h.float(),p.float(),y,fields) if use_float else gram(h,p,y,fields)
    for r,m in enumerate(fields):
        m=m/m.sum(1,keepdim=True)
        T=m@torch.einsum('tv,td->tvd',x,h).flatten(1)
        P=m@torch.einsum('tv,td->tvd',p,h).flatten(1)
        G=torch.stack([torch.autograd.grad((l*logp[range(len(y)),y]).sum(),a,retain_graph=True)[0].flatten() for l in m])
        torch.testing.assert_close(G,T-P)
        ref=[m@h,m@x,m@(x-p),T,P,G]
        target=torch.stack([z@z.T for z in ref]+[T@P.T])
        torch.testing.assert_close(got[r],target,atol=2e-6 if use_float else 1e-11,rtol=1e-6 if use_float else 1e-11)
        torch.testing.assert_close(cosine(got[r,:6]).diagonal(dim1=-2,dim2=-1),torch.ones((6,8),dtype=torch.double))

def test_strict_pair_margin():
    import numpy as np
    from analysis import weights, scores, family_mean
    rng=np.random.default_rng(44)
    for m in range(2,7):
        y=np.array([1]*m+[0]*(8-m))
        x=rng.normal(size=(6,8,14))
        k=x@x.transpose(0,2,1)
        d,i,j=scores(y,np.concatenate([k,k[0:1]]))
        np.testing.assert_allclose(d[:-1].mean(1),(k*weights(y)).sum((1,2)))
        assert np.all(np.diag(weights(y))==0)
    mat=np.array([[1.,2.],[3.,6.],[0.,2.]])
    np.testing.assert_allclose(family_mean(mat,np.array([0,0,1]),np.array([2,1])),[[2,4],[0,2]])

def test_pair_split():
    import numpy as np
    from analysis import weights
    rng=np.random.default_rng(100)
    x,p=rng.normal(size=(2,8,13))
    y=np.array([0,0,1,1,0,0,1,0])
    a=lambda f,g:((f@g.T)*weights(y)).sum()
    np.testing.assert_allclose(a(x-p,x-p),a(x,x)+a(p,p)-2*a(x,p))
