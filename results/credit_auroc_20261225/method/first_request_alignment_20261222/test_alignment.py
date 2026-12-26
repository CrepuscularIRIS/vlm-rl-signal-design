import itertools
import pytest
import torch
from alignment import first_request,token_kernel,stats

def data():
    rng=torch.Generator().manual_seed(20261222)
    h=torch.randn((21,7),dtype=torch.double,generator=rng)
    w=torch.randn((17,7),dtype=torch.double,generator=rng,requires_grad=True)
    x=torch.randint(17,(21,),generator=rng)
    return h,w,x

@pytest.mark.parametrize('b',[1,7,128])
def test_head_grad(b):
    h,w,x=data()
    z=h@w.T
    p=z.log_softmax(1)[torch.arange(len(x)),x]
    g=torch.stack([torch.autograd.grad(t,w,retain_graph=True)[0].flatten() for t in p])
    torch.testing.assert_close(token_kernel(h,z,x,b),g@g.T,atol=1e-10,rtol=1e-10)

@pytest.mark.parametrize('m,n',[(2,2),(2,5),(3,5),(4,4),(6,2)])
def test_split(m,n):
    g=data()[0][:m+n]; y=torch.tensor([1]*m+[0]*n); a=stats(g@g.T,y)
    def splits(rows):
        for ix in itertools.combinations(range(len(rows)),len(rows)//2):
            k=torch.zeros(len(rows),dtype=torch.bool);k[list(ix)]=True
            yield rows[k].mean(0),rows[~k].mean(0)
    brute=torch.stack([(s1-f1)@(s2-f2) for s1,s2 in splits(g[:m]) for f1,f2 in splits(g[m:])]).mean()
    torch.testing.assert_close(a['A'],brute)
    torch.testing.assert_close(a['naive'],a['A']+a['noise'])
    c=a['loo'];torch.testing.assert_close(c[:m].mean()-c[m:].mean(),brute)
    assert abs(float(a['permuted'].mean()))<1e-10

def test_noise():
    a=stats(torch.eye(8),torch.tensor([0,1]*4))
    assert a['A']==0 and a['naive']>0
    assert stats(torch.eye(4).repeat(2,2),torch.tensor([0]*4+[1]*4))['A']<0
    with pytest.raises(ValueError):stats(torch.eye(8),torch.tensor([1]+[0]*7))

@pytest.mark.parametrize('seq',[False,True])
def test_mask(seq):
    h,w,x=data();owner=torch.arange(21)%5; field=torch.arange(21)//5%3
    y=torch.tensor([1,1,0,0,0]);lengths=torch.arange(5)+16 if seq else None
    a=first_request(h,h@w.T,x,owner,field,y,policy_lengths=lengths,block=5)
    torch.testing.assert_close(a['joint']['components'].sum(),a['joint']['A'])
    vals=(h@w.T).log_softmax(1)[torch.arange(len(x)),x]
    g=[]
    for i in range(len(y)):
        ids=(owner==i)&(field!=2)
        v=vals[ids].sum()/(lengths[i] if seq else ids.sum())
        g.append(torch.autograd.grad(v,w,retain_graph=True)[0].flatten())
    G=torch.stack(g)
    torch.testing.assert_close(stats(G@G.T,y)['A'],a['joint']['A'])

def test_frozen_group():
    from alignment import group_probe
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head=torch.nn.Linear(7,17,bias=False,dtype=torch.double)
        def get_output_embeddings(self):return self.head
    model=Fake().eval()
    h,w,x=data()
    model.head.weight.data.copy_(w.detach())
    labels=[1,1,0,0]
    spans=dict(caption=[1,2],box=[3],answer=[4])
    rows=[(h[i:i+5],x[i:i+5],spans,5) for i in range(4)]
    out=group_probe(model,rows,labels,block=6)
    grads=[]
    for z,ids,_,_ in rows:
        score=model.head(z[:3]).log_softmax(-1)[range(3),ids[1:4]].mean()
        grads.append(torch.autograd.grad(score,model.head.weight)[0].flatten())
    g=torch.stack(grads)
    a=stats(g@g.T,torch.tensor(labels))['A']
    torch.testing.assert_close(out['per_token']['joint']['A'],a)
    torch.testing.assert_close(out['sequence']['joint']['A'],a*(3/5)**2)
    with pytest.raises(ValueError):group_probe(model.train(),rows,labels)


def test_delay_projection():
    from alignment import delay_projection
    g=data()[0][:8]
    h=data()[0][8:10]
    y=torch.tensor([1,1,0,0,1,0,0,0])
    ix=[0,4]
    N=torch.arange(8)+120
    K=g@g.T
    cross=h@g.T
    result=delay_projection(K,cross,y,ix,N)
    for j,i in enumerate(ix):
        d=g[(y==1)&(torch.arange(8)!=i)].mean(0)-g[y==0].mean(0)
        torch.testing.assert_close(result['delta'][j],.25*(g[i]-h[j])@d/N[i])
        torch.testing.assert_close(result['delay'][j],(.25*g[i]+.75*h[j])@d/N[i])
    assert delay_projection(K,cross[:0],y,[],N) is None
    with pytest.raises(ValueError):delay_projection(K,cross,y,[0,2],N)
    torch.testing.assert_close(delay_projection(K,K[ix],y,ix,N)['delta'],torch.zeros(2,dtype=g.dtype))
