"""Offline illustration on an already eligible record. No actor or optimizer imports."""
from math import log,log1p,isclose,fsum,isfinite
def allocation(gold,log_gold,kind,lengths,rho=0.25,rule='guarded'):
    """Inputs are the existing scores for D0,...,Dn. Call only on eligible
    mixed-group success, after the usual mask checks. Returns (1-based
    back request, tuple of per-token increments by request)."""
    assert kind in ('G2','G4') and rho in (0.,.25)
    assert len(gold)==len(log_gold)==len(lengths)+1 and min(lengths)>0
    tau=.06209738914294238 if kind=='G2' else .01
    hits=[j for j in range(2,len(gold)) if abs(gold[j-1]-gold[j-2])<=tau and gold[j]>max(gold[j-1],gold[j-2])+tau]
    per=[0.]*len(lengths)
    if not hits:return None,tuple(per)
    def phi(j):
        if kind=='G4':return log_gold[j]
        p=min(1-1e-12,max(1e-12,gold[j]))
        return log(p)-log1p(-p)
    def score(j):
        if rule in ('odds','guarded'):return phi(j)-phi(j-1)
        if rule=='positive':return gold[j]-gold[j-1]
        if rule=='surplus':return gold[j]-max(gold[j-2:j])
        raise ValueError(rule)
    j=hits[0] if rule=='gate' else max(range(2,len(gold)),key=score)
    if rule=='guarded':
        old=hits[0]
        # Score only challengers with a materially larger Gold gain.
        cutoff=gold[old]-gold[old-1]+tau
        j=max([old]+[k for k in range(2,len(gold)) if gold[k]-gold[k-1]>cutoff],key=score)
    assert gold[j]>gold[j-1] and isfinite(phi(j))
    per[j-2]=rho/lengths[j-2];per[j-1]=(1-rho)/lengths[j-1]
    assert isclose(fsum(a*b for a,b in zip(per,lengths)),1.)
    return j,tuple(per)
if __name__=='__main__':
    from stats import E
    import json
    from collections import Counter
    for tag,rho in [('immediate',0.),('delay',.25)]:
        f=next((E.parents[2]/'pair_credit_log_20261224/raw/formal_v1_grpo').glob('*'+tag+'/cost_rollouts.jsonl'))
        counts=Counter()
        for x in map(json.loads,f.open()):
            w=x.get('fw')
            if not w:continue
            assert x['Y']==1 and not x['raw_all']
            args=[w['gold'],w['log_gold'],x['kind'],w['lengths'],rho]
            j,d=allocation(*args,'gate')
            assert j==next(iter(w['second_turns']),None)
            assert sum(abs(p-q)*n for p,q,n in zip(d,w['actual_delta'],w['lengths']))<.0004
            counts['ready']+=1
            counts['gate']+=int(j is not None)
            for rule in ['odds','positive','surplus','guarded']:
                i,t=allocation(*args,rule)
                assert (i is None)==(j is None)
                counts[rule+'_moves']+=int(i!=j)
        print(tag,dict(counts))
