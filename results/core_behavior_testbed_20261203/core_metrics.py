"""Pure CPU core metric definitions; input is terminal receipts, not images or geometry."""
from collections import defaultdict
from statistics import mean

def summarize(rows, n=8):
    """Every measured family must contain all n slots. Infrastructure failures are not measured."""
    groups=defaultdict(dict)
    for r in rows:
        assert r['Y'] in (0,1) and (not r['Y'] or r['complete'])
        assert r['draw'] not in groups[r['family']]
        assert isinstance(r['crops'],int) and r['crops']>=0
        groups[r['family']][r['draw']]=r
    assert groups and all(set(g)==set(range(n)) for g in groups.values())
    rr=[r for g in groups.values() for r in g.values()]
    correct=[r for r in rr if r['Y']]
    return dict(n_families=len(groups),n_draws=len(rr),pass1=mean(r['Y'] for r in rr),
        pass8=mean(any(r['Y'] for r in g.values()) for g in groups.values()) if n==8 else None,
        first_request=mean(bool(r['first_request']) for r in rr),
        completion=mean(bool(r['complete']) for r in rr),
        zero_budget_request=sum(bool(r['zero_budget_request']) for r in rr),
        mean_crops=mean(r['crops'] for r in rr),
        mean_crops_correct=mean(r['crops'] for r in correct) if correct else None,
        mean_output_tokens=mean(r['tokens'] for r in rr) if all(r.get('tokens') is not None for r in rr) else None)

def continue_index(states):
    c=states['C']['first_request']
    u=mean(states[s]['first_request'] for s in ('B','M','T'))
    return dict(clear=c,nonclear=u,J=u-c)

def mcy(a5,a11,k5,k11,complete_same_queries):
    if not complete_same_queries or None in (a5,a11,k5,k11) or k11<=k5:
        return None
    return 100*(a11-a5)/(k11-k5)
