"""First-request diagnostic only. Inputs must be from one root, one frozen state.
No training hook. No reward or credit writes. No approximate top-k substitution.
"""
from itertools import combinations
import torch


@torch.no_grad()
def token_kernel(hidden, logits, targets, block=8192):
    """Exact direct output-projection gradient Gram for selected positions.
    h[t] and logits[t] PREDICT targets[t] (gather at position k-1).
    Full logits can be freed after this call. FP32 accumulation unless FP64.
    """
    if hidden.ndim != 2 or logits.ndim != 2 or not len(hidden) or block < 1:
        raise ValueError('expected nonempty [T,H], [T,V], positive block')
    n,v=logits.shape
    if len(hidden)!=n or targets.shape!=(n,) or targets.dtype!=torch.long or v==0:
        raise ValueError('unaligned positions or labels')
    if not ((targets>=0)&(targets<v)).all(): raise ValueError('token out of range')
    dtype=torch.float64 if logits.dtype==torch.float64 else torch.float32
    h=hidden.to(dtype)
    z=torch.full((n,),-torch.inf,device=h.device,dtype=dtype)
    for start in range(0,v,block):
        b=logits[:,start:start+block].to(dtype)
        z=torch.logaddexp(z,b.logsumexp(dim=1))
    rr=torch.zeros((n,n),device=h.device,dtype=dtype)
    for start in range(0,v,block):
        r=(logits[:,start:start+block].to(dtype)-z[:,None]).exp()
        # r = probability - onehot. Reversing both signs preserves the Gram.
        col=(targets-start).view(-1,1)
        pick=(col>=0)&(col<r.shape[1])
        r.scatter_add_(1,col.clamp(0,r.shape[1]-1),-pick.to(dtype))
        rr.addmm_(r,r.T)
    result=rr*(h@h.T)
    if not torch.isfinite(result).all():raise ValueError('nonfinite kernel')
    return result


def contrasts(y, *, dtype=torch.float64):
    if y.ndim!=1 or not ((y==0)|(y==1)).all():raise ValueError('binary Y required')
    s=(y==1).to(dtype); f=1-s
    m,n=int(s.sum()),int(f.sum())
    if min(m,n)<2:raise ValueError('insufficient support: need 2+ per class')
    return s,f,m,n


def u_matrix(y, dtype=torch.float64):
    s,f,m,n=contrasts(y,dtype=dtype)
    u=(s[:,None]*s[None,:])/(m*(m-1))+(f[:,None]*f[None,:])/(n*(n-1))
    u-=(s[:,None]*f[None,:]+f[:,None]*s[None,:])/(m*n)
    u.fill_diagonal_(0)
    return u


def stats(K,y):
    """One group. U has units of squared gradient. Preserve negative estimates."""
    if K.shape!=(len(y),len(y)) or not torch.isfinite(K).all():
        raise ValueError('bad Gram')
    K=K.double()
    s,f,m,n=contrasts(y)
    U=(u_matrix(y)*K).sum()
    d=s/m-f/n
    off=K-torch.diag(K.diag())
    loo=(off@s)/(m-s)-(off@f)/(n-f)
    scale=K.diag().mean()
    # Trace of within-class sample covariance, divided by class size.
    noise=sum((q@K.diag()-q@K@q/count)/(count*(count-1))
              for q,count in ((s,m),(f,n)))
    # Exact fixed-count permutation control. The permutations are NOT replications.
    lab=torch.zeros((len(list(combinations(range(len(y)),m))),len(y)),
                    device=y.device,dtype=torch.float64)
    for j,ix in enumerate(combinations(range(len(y)),m)):
        lab[j,list(ix)]=1.
    neg=1-lab
    null=((lab@off)*lab).sum(1)/(m*(m-1))+((neg@off)*neg).sum(1)/(n*(n-1))
    null-=2*((lab@off)*neg).sum(1)/(m*n)
    return dict(A=U,scale=scale,A_rel=U/scale if scale>0 else None,
                naive=d@K@d,noise=noise,loo=loo,permuted=null)


def first_request(hidden, logits, targets, owner, field, y, *, policy_lengths=None, block=8192):
    """Compact selected positions of G valid trajectories. Fields 0=Caption,
    1=BBox, 2=Answer. Supply arrays in identical order. No Source on first crop.
    Default per-field token means. Optional N_i replicates sequence reduction.
    """
    if owner.shape!=targets.shape or field.shape!=targets.shape or owner.dtype!=torch.long:
        raise ValueError('position metadata')
    if not ((owner>=0)&(owner<len(y))&(field>=0)&(field<=2)).all():
        raise ValueError('bad owner or field')
    if field.dtype!=torch.long:raise ValueError('integer field required')
    contrasts(y)
    tk=token_kernel(hidden,logits,targets,block).double()
    return _fields(tk,owner,field,y,policy_lengths)


def _fields(tk,owner,field,y,policy_lengths):
    inc=(owner[None,:]==torch.arange(len(y),device=owner.device)[:,None])
    masks={k:(inc&(field==v)[None,:]).double() for v,k in enumerate(['caption','box','answer'])}
    masks['joint']=masks['caption']+masks['box']
    if any((q.sum(1)==0).any() for q in masks.values()):
        raise ValueError('missing field; filter outside kernel')
    if policy_lengths is not None:
        if policy_lengths.shape!=y.shape or (policy_lengths<inc.sum(1)).any():
            raise ValueError('bad policy lengths')
    out={};weights={}
    for name,q in masks.items():
        denominator=q.sum(1) if policy_lengths is None else policy_lengths
        w=q/denominator[:,None]
        weights[name]=w
        out[name]=stats(w@tk@w.T,y)
    # Joint = caption contribution + box contribution + two cross terms,
    # all with the SAME denominator as joint, including unequal lengths.
    l=weights['joint']*(field==0)[None,:]
    r=weights['joint']*(field==1)[None,:]
    u=u_matrix(y)
    out['joint']['components']=torch.stack([(u*(a@tk@b.T)).sum() for a,b in
                                            [(l,l),(r,r),(l,r),(r,l)]])
    return out


@torch.no_grad()
def group_probe(model, captures, y, block=8192):
    """Frozen HF replay adapter. Pass only valid rows from ONE same-question G8.
    Each capture is a tuple of (hidden, ids, field positions, policy length).
    Hidden [L,H] is the final normalized state entering the unmodified linear LM head,
    ids [L] are actual expanded token ids, positions are absolute in the same sequence.
    No sampling. Returns field diagnostics for both reduction conventions.
    """
    if model.training or len(captures)!=len(y) or len(y)>8:
        raise ValueError('expected one frozen eval-mode group')
    labels_y=torch.as_tensor(y)
    contrasts(labels_y)
    head=model.get_output_embeddings()
    if not isinstance(head,torch.nn.Linear) or head.bias is not None:
        raise ValueError('requires bias-free linear projection')
    chunks=[]; labels=[]; fields=[]; owners=[]; lengths=[]
    for i,(h,ids,spans,length) in enumerate(captures):
        if ids.ndim!=1 or h.ndim!=2 or len(h)!=len(ids) or length<=0:
            raise ValueError('incompatible history')
        positions=[]; tags=[]
        for j,name in enumerate(('caption','box','answer')):
            ix=list(spans[name])
            positions.extend(ix); tags.extend([j]*len(ix))
        if not positions or min(positions)<1 or max(positions)>=len(ids) or len(set(positions))!=len(positions):
            raise ValueError('invalid or overlapping token positions')
        k=torch.tensor(positions,device=h.device,dtype=torch.long)
        chunks.append(h[k-1]);labels.append(ids.to(h.device)[k])
        fields.extend(tags);owners.extend([i]*len(tags));lengths.append(length)
    h=torch.cat(chunks)
    def tensor(x):return torch.as_tensor(x,device=h.device,dtype=torch.long)
    x=torch.cat(labels)
    logits=head(h)
    tk=token_kernel(h,logits,x,block).double()
    del logits
    owner,field,y=tensor(owners),tensor(fields),tensor(labels_y)
    return {key:_fields(tk,owner,field,y,div)
            for key,div in [('per_token',None),('sequence',tensor(lengths))]}


@torch.no_grad()
def delay_projection(first_gram, second_first, y, selected, policy_lengths,
                     rho=0.25, beta=1.0):
    """Offline only. Both inputs use per-request MEAN gradients.
    first_gram[i,j] = <first i, first j>. second_first[a,j] = <second i_a, first j>
    where i_a=selected[a] is a success passing the *first pair* gate.
    No gradient of the gate, no optimizer or clip effects. Empty selection = missing.
    """
    contrasts(y)
    n=len(y)
    if first_gram.shape!=(n,n) or second_first.shape!=(len(selected),n):
        raise ValueError('request matrix shape')
    if not torch.isfinite(first_gram).all() or not torch.isfinite(second_first).all():
        raise ValueError('nonfinite projection')
    if policy_lengths.shape!=(n,) or not torch.isfinite(policy_lengths).all() or (policy_lengths<=0).any():
        raise ValueError('policy lengths')
    if not 0<=rho<=1 or not 0<=beta<float('inf'):
        raise ValueError('bad credit parameters')
    if len(selected)==0:return None
    ix=torch.as_tensor(selected,device=y.device)
    if ix.dtype!=torch.long or ix.ndim!=1 or len(ix.unique())!=len(ix) or not ((ix>=0)&(ix<n)).all():
        raise ValueError('bad selected indices')
    if not (y[ix]==1).all():raise ValueError('use only selected successful pairs')
    s,f,m,b=contrasts(y)
    skip=torch.arange(n,device=y.device)[None,:]==ix[:,None]
    d=(s[None,:]-skip.double())/(m-1)-f[None,:]/b
    scale=beta/policy_lengths[ix].double()
    early=(first_gram[ix].double()*d).sum(1)*scale
    immediate=(second_first.double()*d).sum(1)*scale
    delta=rho*(early-immediate)
    return dict(immediate=immediate,early=early,delay=immediate+delta,delta=delta)
