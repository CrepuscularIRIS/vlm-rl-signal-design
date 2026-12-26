"""Descriptive recount only. Run with python recount.py, no model loads."""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
cc=out.parents[1]/'ideaspark_run/condition-continue-credit'
bank=out.parent/'state_bank_20261218/bank'
def read(p):
    with p.open() as f:
        for line in f: yield json.loads(line)
models=defaultdict(dict)
for x,y in zip(read(bank/'state.jsonl'),read(bank/'labels.jsonl'),strict=True):
    assert x['key']==y['key']
    if x['split']=='panel':
        assert x['temperature']==.7 and x['uid'] not in models[x['readout']]
        models[x['readout']][x['uid']]=(x,y)
result={}
for tag,data in models.items():
    assert len(data)==len({x['family'] for x,y in data.values()})==152
    lp=np.array([x['lp'] for x,y in data.values()])
    n=np.array([[pair[0] for pair in y['draws']] for x,y in data.values()])
    assert n.shape==(152,8)
    d=result[tag]={}
    for T in [.7,1.]:
        p=np.exp(lp/T)
        p/=p.sum(1,keepdims=True)
        e=p[:,:3].sum(1)
        if T==.7:assert np.allclose(e,[x['p_continue'] for x,y in data.values()])
        c=e>=.99
        s=e<=.01
        d[str(T)]=dict(stop=int(sum(s)),cont=int(sum(c)),sat=int(sum(s|c)),one_word=int(sum(p.max(1)>=.99)),abstain_max=float(p[:,4].max()),sat_cont_multi_length=int(sum(c&(n.min(1)>0)&(np.ptp(n,axis=1)>0))),expected_both=float((1-e**8-(1-e)**8).sum()),proxy=float(e.mean()))
    d['realized']=dict(all_stop=int(sum(n.max(1)==0)),all_cont=int(sum(n.min(1)>0)),both=int(sum((n.min(1)==0)&(n.max(1)>0))),all_cont_diff_length=int(sum((n.min(1)>0)&(np.ptp(n,axis=1)>0))),cont=float((n>0).mean()),mean_N=float(n.mean()),mean_N_given_positive=float(n[n>0].mean()))
C={'locate','re_examine','fallback'}
S={'commit','abstain'}
blocks={}
for tag,path in [('B',cc/'v6_min_training_20261206/step16_audit/baselines/results/B.jsonl'),('B51',cc/'c2c_router_stage2_20261206/results/B51.jsonl')]:
    counts=Counter()
    group=defaultdict(dict)
    first=defaultdict(Counter)
    valid_stop=set()
    for row in read(path):
        if row['arm']!='K': continue
        uid=row['uid']
        assert row['natural_prefix']==models['B'][uid][0]['prefix']
        n=row['new_crops']
        assert n==len(row['boxes'])-1
        assert row['rep'] not in group[uid]
        group[uid][row['rep']]=n
        words=[t['parsed'].get('behavior') for t in row['turns']]
        if tag=='B':
            assert n==models[tag][uid][1]['draws'][row['rep']][0]
        w=words[0]
        if n==0 and w=="commit" and row["terminal"]=="answer":valid_stop.add(uid)
        first[str(w)][str(n)]+=1
        counts['n']+=1
        counts['unknown']+=int(w not in C|S)
        counts['mismatch_known']+=int(w in C|S and ((w in C)!=(n>0)))
        counts['all_turns_match_count']+=int(sum(m in C for m in words)==n)
        counts['last_word_stop']+=int(words[-1] in S)
        counts['normal_terminal']+=int(row['terminal']=='answer')
        counts['normal_and_exact_pattern']+=int(row['terminal']=='answer' and len(words)==n+1 and words[-1] in S and all(m in C for m in words[:-1]))
    assert len(group)==152 and all(set(g)==set(range(8)) for g in group.values())
    n=np.array([list(g.values()) for g in group.values()])
    blocks[tag]=np.array([[group[uid][i] for i in range(8)] for uid in sorted(group)])
    result.setdefault(tag,{})['word_counts']=dict(totals=counts,first=first,all_stop=int(sum(n.max(1)==0)),all_cont=int(sum(n.min(1)>0)),both=int(sum((n.min(1)==0)&(n.max(1)>0))),all_cont_diff_length=int(sum((n.min(1)>0)&(np.ptp(n,axis=1)>0))),cont=float((n>0).mean()),mean_N=float(n.mean()),mean_N_given_positive=float(n[n>0].mean()))
    result[tag]["word_counts"]["both_normal_stop"]=sum(max(group[u].values())>0 for u in valid_stop)
(out/'counts.json').write_text(json.dumps(result,indent=2)+'\n')
a,b=blocks['B'],blocks['B51']
w=np.random.default_rng(20261218).multinomial(152,np.ones(152)/152,size=10000)/152
def ci(x):
    return [float(x[0]),*np.quantile(x[1:], [.025,.975]).tolist()]
w=np.vstack([np.ones(152)/152,w])
def stat(N):
    e=w @ (N>0).mean(1)
    m=w @ N.mean(1)
    return e,m,m/e
e0,m0,l0=stat(a)
e1,m1,l1=stat(b)
ac=(e1-e0)*(l0+l1)/2
lc=(l1-l0)*(e0+e1)/2
assert np.allclose(m1-m0,ac+lc)
all_continue=(a.min(1)>0)&(b.min(1)>0)
r=dict(delta_e=ci(e1-e0),delta_n=ci(m1-m0),delta_L=ci(l1-l0),entry=ci(ac),length=ci(lc),both_all_continue=int(all_continue.sum()),delta_n_both_all=ci((w[:,all_continue]@(b-a)[all_continue].mean(1))/w[:,all_continue].sum(1)))
print(r)
(out/'paired.json').write_text(json.dumps(r,indent=2)+'\n')
