"""Same-position feature Grams. Matrices over tokens, never vocab x hidden gradients."""
import torch

NAMES=('H','X','U','T','P','G','TP')
FIELDS=('caption','bbox','joint')

def gram(h,p,y,w):
    # columns correspond to active token positions; w is [3,8,N]
    assert h.shape[0]==p.shape[0]==len(y)==w.shape[-1] and w.shape[:2]==(3,8)
    assert h.dtype==p.dtype and y.dtype==torch.long
    hh=h@h.T
    xx=(y[:,None]==y[None,:]).to(h.dtype)
    xp=p.index_select(1,y).T.contiguous()
    pp=p@p.T
    # Independent path, no subtraction of the two nearly parallel aggregated vectors.
    residual=p.neg()
    residual.scatter_add_(1,y[:,None],torch.ones_like(y[:,None],dtype=p.dtype))
    uu=residual@residual.T
    w=w.double()
    w=w/w.sum(2,keepdim=True)
    k=torch.stack((hh,xx,uu,xx*hh,pp*hh,uu*hh,xp*hh)).double()
    out=(w[:,None,:,:]@k[None,:,:,:])@w[:,None,:,:].transpose(-2,-1)
    return out

def cosine(k):
    n=k.diagonal(dim1=-2,dim2=-1).clamp(min=0).sqrt()
    return k/(n[...,None,:]*n[...,:,None]).clamp(min=1e-30)
