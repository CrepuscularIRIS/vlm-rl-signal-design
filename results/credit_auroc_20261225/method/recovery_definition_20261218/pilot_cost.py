"""Reuse fixed-history K8. One index plays the old attempt, a different one the pilot.
Average all permissible splits within each family. No feedback to training.
"""
from pathlib import Path
import json
from math import comb
from collections import defaultdict
import numpy as np
P=Path(__file__).resolve().parent
D=P.parents[1]/'ideaspark_run/condition-continue-credit'
files={'B16':'v6_min_training_20261206/step16_audit/baselines/results/B.jsonl','B51':'c2c_router_stage2_20261206/results/B51.jsonl'}
bank=P.parent/'state_bank_20261218/bank'
prefix={x['uid']:(x['family'],x['prefix']) for x in map(json.loads,(bank/'state.jsonl').open()) if x['split']=='panel' and x['readout']=='B'}
assert len(prefix)==len({f for f,p in prefix.values()})==152
def mixed(left,vis=False):
    n=len(left)
    good=sum(r['Y'] and (not vis or r['new_crops']>0) for r in left)
    bad=sum(not r['Y'] for r in left)
    return 1-(comb(n-good,4)+comb(n-bad,4)-comb(n-good-bad,4))/comb(n,4)
def per(g,only_immediate):
    res=np.zeros(10)
    for i,r in enumerate(g):
        if r['Y'] or not r['legal'] or r['terminal']!='answer' or (only_immediate and r['new_crops']): continue
        rem=g[:i]+g[i+1:]
        for j,z in enumerate(rem):
            left=rem[:j]+rem[j+1:]
            ok=z['Y']
            cost=sum(v['generated_tokens'] for v in left)*4/6
            q=mixed(left)
            v=mixed(left,True)
            res+=np.array([1,ok,q,q*ok,cost,z['generated_tokens']+ok*cost,v,v*ok,ok*z['new_crops']>0,ok*cost],float)/56
    return res
def compare(x):
    a,b,c,d,e,f,v,w,k,_=x.T
    return dict(trigger=b/a,base_mix=c/a,pilot_mix=d/b,per_selected_delta=d/b-c/a,
        mixed_per100draws_base=100*c/(4*a),mixed_per100draws_pilot=100*d/(a+4*b),
        mixed_per10ktok_base=1e4*c/e,mixed_per10ktok_pilot=1e4*d/f,
        token_delta=1e4*(d/f-c/e),new_mixed_per10ktok_base=1e4*v/e,new_mixed_per10ktok_pilot=1e4*w/f,
        new_delta=1e4*(w/f-v/e),pilot_direct_share=1-k/b)
out={}
for tag,path in files.items():
    data=defaultdict(dict)
    for r in map(json.loads,(D/path).open()):
        if r['arm']!='K':continue
        assert r['natural_prefix']==prefix[r['uid']][1] and r['Y'] in (0,1)
        assert r['rep'] not in data[r['uid']] and 0<=r['new_crops']<=4 and r['generated_tokens']>0
        data[r['uid']][r['rep']]=r
    assert set(data)==set(prefix)
    for immediate in [True,False]:
        raw=np.asarray([per([data[u][i] for i in range(8)],immediate) for u in sorted(prefix)])
        use=raw[raw[:,0]>0]
        n=len(use)
        rng=np.random.default_rng(20261218)
        w=rng.multinomial(n,np.full(n,1/n),size=10000)
        t=np.vstack([use.sum(axis=0),w@use])
        with np.errstate(divide='ignore',invalid='ignore'):
            q=compare(t)
        result={'families':n,'eligible_draws':int(round(use[:,0].sum()*8)),'families_with_pilot_success':int(sum(use[:,1]>0)),
        'estimate_lo_hi':{k:[float(a[0]),*np.nanquantile(a[1:],[.025,.975]).tolist()] for k,a in q.items()}}
        key=tag+('_immediate' if immediate else '_any_error')
        out[key]=result
        print(key,n,result['eligible_draws'],result['families_with_pilot_success'],{k:[round(i,3) for i in a] if 'delta' in k else round(a[0],3) for k,a in result['estimate_lo_hi'].items()})
(P/'pilot_cost.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
