import pytest
import torch
from transfer import decompose

@pytest.mark.parametrize('m',[2,3,4,6])
def test_against_explicit_loo(m):
    rng=torch.Generator().manual_seed(m)
    g={f:torch.randn(8,15,generator=rng,dtype=torch.float64) for f in ('request','answer','other')}
    y=torch.tensor([1]*m+[0]*(8-m))
    a=(y.double()-y.double().mean())/(y.double().std()+1e-6)
    K={(f,t):x@z.T for f,x in g.items() for t,z in g.items()}
    for t in ('request','answer'):
        obj=decompose(K,y,t,correction=1)
        loo=[]
        for i in range(8):
            keep=torch.arange(8)!=i
            loo.append(g[t][keep & (y==1)].mean(0)-g[t][keep & (y==0)].mean(0))
        d=torch.stack(loo)
        for f,x in g.items():
            torch.testing.assert_close(obj['B'][f],(a[:,None]*x*d).sum()/8)
        torch.testing.assert_close(obj['B_all'],(a[:,None]*sum(g.values())*d).sum()/8)
    torch.testing.assert_close(decompose(K,y)['B']['answer'],decompose(K,y,'answer')['B']['request'])

def test_missing_and_cancel():
    y=torch.tensor([1,1,1,1,0,0,0,0])
    k=y.double()[:,None]*y.double()[None,:]
    K={('request','request'):k,('answer','request'):-k}
    out=decompose(K,y)
    assert out['A']==1 and out['B_all'] is None and out['observed_sum']==0
    K['other','request']=k*0
    assert decompose(K,y)['B_all']==0
    with pytest.raises(ValueError):decompose(K,y[:-1])


def test_unequal_token_coverage():
    from transfer import field_grams
    L=torch.arange(8)+4
    owner=torch.repeat_interleave(torch.arange(8),L)
    field=torch.tensor([j for l in L for j in ([0]*(int(l)-2)+[1,2])])
    x=torch.randn(len(owner),9,generator=torch.Generator().manual_seed(7),dtype=torch.double)
    K=field_grams(x@x.T,owner,field,L)
    target=torch.stack([x[(owner==i)&(field==0)].sum(0)/L[i] for i in range(8)])
    full=torch.stack([x[owner==i].mean(0) for i in range(8)])
    torch.testing.assert_close(sum(K[f,'request'] for f in ('request','answer','other')),full@target.T)
    keep=field!=2
    partial=field_grams(x[keep]@x[keep].T,owner[keep],field[keep],L)
    assert ('other','request') not in partial
    with pytest.raises(ValueError):field_grams(x[:-1]@x[:-1].T,owner[:-1],field[:-1],L)
