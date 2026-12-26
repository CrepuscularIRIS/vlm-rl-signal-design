"""Offline A/B decomposition at ratio 1. No rewards, trainer hooks, or sampling.
K maps (source, target) to an [8,8] matrix. Each request/Answer gradient uses
the SAME sequence denominator N_i. Other = all remaining active policy tokens.
A missing source is unobserved, never silently counted as zero.
"""
import torch
from alignment import contrasts, u_matrix


@torch.no_grad()
def decompose(K, y, target='request', *, eps=1e-6, correction=1):
    """Returns head-only, cross-trajectory GRPO projections, not optimizer deltas.
    Set epsilon and std correction to the actual trainer values for weight replay.
    """
    if y.ndim!=1 or len(y)!=8 or correction not in (0,1) or not 0<=eps<float('inf'):
        raise ValueError('require full G8, valid std convention')
    contrasts(y)
    values=y.double()
    p=values.mean()
    c=p*(1-p)/(values.std(correction=correction)+eps)
    u=u_matrix(y)
    if target not in ('request','answer'):
        raise ValueError('bad target')
    raw={}
    for source in ['request','answer','other']:
        if (source,target) not in K:continue
        matrix=K[source,target].double()
        if matrix.shape!=u.shape or not torch.isfinite(matrix).all():
            raise ValueError('invalid cross kernel')
        raw[source]=(matrix*u).sum()
    if target not in raw:raise ValueError('missing target self kernel')
    b={key:c*value for key,value in raw.items()}
    return dict(A=raw[target],factor=c,B=b,observed_sum=sum(b.values()),
                B_all=sum(b.values()) if len(b)==3 else None)


@torch.no_grad()
def field_grams(token_gram, owner, field, policy_lengths):
    """Build cross kernels from selected tokens for a small full G8.
    field 0=request, 1=terminal answer, 2=all remaining active policy positions.
    A partial 'other' bucket is invalid. For long sequences use streaming blocks
    instead of materializing all pairs. Positional correctness is caller supplied.
    """
    if (owner.ndim!=1 or field.shape!=owner.shape or policy_lengths.shape!=(8,) or
        owner.dtype!=torch.long or field.dtype!=torch.long or policy_lengths.dtype!=torch.long or
        not ((owner>=0)&(owner<8)&(field>=0)&(field<3)).all()):
        raise ValueError('bad token metadata')
    if token_gram.shape!=(len(owner),len(owner)) or not torch.isfinite(token_gram).all():
        raise ValueError('bad token gram')
    valid=(owner[None,:]==torch.arange(8,device=owner.device)[:,None])
    counts=valid.sum(1)
    if (counts>policy_lengths).any() or ((field==2).any() and (counts!=policy_lengths).any()):
        raise ValueError('partial coverage')
    weights={}
    for idx,name in enumerate(('request','answer','other')):
        if idx==2 and not (field==2).any():continue
        mask=valid & (field==idx)[None,:]
        if idx!=2 and (mask.sum(1)==0).any():raise ValueError('missing request or answer')
        weights[name]=mask.double()/policy_lengths[:,None]
    k=token_gram.double()
    return {(f,t):w@k@weights[t].T for f,w in weights.items() for t in ('request','answer')}
