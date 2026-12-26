"""Descriptive cross-tabulation of existing B51 scores. No model calls."""
import csv, json, math, random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'ideaspark_run/condition-continue-credit'
Q = ROOT / 'three_questions_20261213'
words = [' commit', ' locate', ' re_examine', ' fallback']
def read(path):
    return json.loads(path.read_text())
def prob(d, keys):
    x = [math.exp(d[k]) for k in keys]
    assert all(math.isfinite(p) for p in x) and sum(x)>0
    return [p/sum(x) for p in x]
def tv(a,b):
    return sum(abs(x-y) for x,y in zip(a,b))/2
def best(a):
    return {i for i,x in enumerate(a) if x==max(a)}
with (ROOT/'locate_evidence_20261216/controlled.csv').open() as stream:
    gold = {r['uid']:r for r in csv.DictReader(stream)}
rows = []
for q in read(Q/'panel.json'):
    if not q.get('miss'):
        continue
    uid=q['uid']
    r=read(Q/'receipt/rows'/(uid+'.json'))
    assert uid==r['uid'] and gold[uid]['sha']==r['sha']
    assert r['sizes']['target']==r['sizes']['miss']
    keys=sorted(r['probes']['target']['option'])
    opts, routes, cont = [], [], []
    for k in ('target','miss'):
        assert q[k]==r['boxes'][k]
        d=r['probes'][k]
        assert keys==sorted(d['option']) and set(words)==set(d['route'])
        assert abs(sum(map(math.exp,d['option'].values()))-1)<1e-5
        assert abs(math.exp(d['option'][q['gt']])-float(gold[uid][k]))<1e-6
        opts.append(prob(d['option'],keys))
        routes.append(prob(d['route'],words))
        cont.append(prob(d['route'],words[1:]))
    a,b=map(best,cont)
    c,d=map(best,routes)
    rows.append(dict(uid=uid,sha=r['sha'],bench=q['bench'],delta_gold=float(gold[uid]['delta']),
        tv_answer=tv(*opts),tv_route=tv(*routes),tv_stop=abs(routes[0][0]-routes[1][0]),
        min_continue=min(1-p[0] for p in routes),tv_continue=tv(*cont),
        both_continue=int(0 not in c|d),tie=int(max(len(a),len(b))>1),
        switch=int(len(a)==len(b)==1 and a!=b),
        hit_top='/'.join(words[i+1].strip() for i in sorted(a)),miss_top='/'.join(words[i+1].strip() for i in sorted(b)),
        both_wrong=int(all(keys.index(q['gt']) not in best(z) for z in opts))))
assert len(rows)==len(set(r['uid'] for r in rows))==555 and len(set(r['sha'] for r in rows))==531
assert sum(abs(r['delta_gold'])<=.05 for r in rows)==224
assert round(mean(r['tv_route'] for r in rows),3)==.839
with (HERE/'pairs.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
def describe(rs,ci=False):
    families=defaultdict(list)
    for r in rs:
        families[r['sha']].append(r['switch'])
    d=dict(n=len(rs),families=len(families),switch=sum(r['switch'] for r in rs),
           ties=sum(r['tie'] for r in rs),both_wrong=sum(r['both_wrong'] for r in rs))
    for k in ['tv_answer','tv_stop','tv_continue','switch']:
        d[k+'_mean']=round(mean(r[k] for r in rs),5)
    d['tv_cont_median']=round(median(r['tv_continue'] for r in rs),5)
    if ci:
        pop=[(sum(f),len(f)) for f in families.values()]
        rng=random.Random(20261219)
        samples=[]
        for _ in range(10000):
            pos,total=zip(*rng.choices(pop,k=len(pop)))
            samples.append(sum(pos)/sum(total))
        samples.sort()
        d['switch_ci']=[samples[249],samples[9749]]
    return d
def subset(t):
    return [r for r in rows if r['tv_answer']<=t and r['both_continue']]
summary={'all':describe(rows),'flat_gold':describe([r for r in rows if abs(r['delta_gold'])<=.05]),
         'flat_answer':describe([r for r in rows if r['tv_answer']<=.05]),
         'both_continue':describe([r for r in rows if r['both_continue']]),
         **{str(t):describe(subset(t),t==.05) for t in [.01,.025,.05,.10]},
         'both_wrong_flat':describe([r for r in subset(.05) if r['both_wrong']]),
         **{b:describe([r for r in subset(.05) if r['bench']==b]) for b in sorted(set(r['bench'] for r in rows))}}
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for k,v in summary.items():print(k,*v.values())
