"""Finite-receipt replay, diagnostics only. No policy fitting."""
from pathlib import Path
from collections import defaultdict,Counter
import json,numpy as np
from itertools import combinations
p=Path(__file__).resolve().parent
d=p.parents[1]/'ideaspark_run/condition-continue-credit'
events=json.load((d/'gold_path_hypothesis_20261212/events.json').open())
s=d/'signal_search_within_20261210'
plan={r['id']:r for r in json.load((s/'design.json').open())}
obs={}
for old,path in [(True,d/'signal_search_rank_20261210'),(False,s)]:
    for file in (path/'expanded').glob('*.json'):
        doc=json.load(file.open())
        for r in doc['items']:
            if r['id'] not in plan:continue
            assert plan[r['id']]['prior_receipt']==old
            k=(r['uid'],r['rep'],r['k'])
            assert k not in obs
            obs[k]=(r['answers'],doc['sha'])
rows=[]
for x in events:
    if x['k']==1:continue
    a,f=obs[x['uid'],x['rep'],x['k']]
    assert len({z['seed'] for side in a.values() for z in side})==8
    b,c=[np.array([v['Y'] for v in a[side]]) for side in ('pre','post')]
    assert len(b)==len(c)==4 and b.sum()==x['before'] and c.sum()==x['after']
    x.update(fam=f,b=b,c=c,direction=np.sign(x['gain']))
    rows.append(x)
assert len(rows)==len(obs)==948 and len(set(x['fam'] for x in rows))==71
def stats(rr):
    fam=defaultdict(list)
    for x in rr:fam[x['fam']].append(x)
    f=list(fam)
    z=sorted(rr,key=lambda x:x['fam'])
    L=len(z);n=len(f)
    b=np.stack([x['b'] for x in z]);c=np.stack([x['c'] for x in z])
    F=np.array([f.index(x['fam']) for x in z])
    w=1/np.bincount(F)[F]
    sign=np.array([x['direction'] for x in z])
    rng=np.random.default_rng(20261218)
    boot=rng.integers(n,size=(10000,n))
    def summ(v):
        val=np.bincount(F,weights=v*w)
        return np.round([val.mean(),*np.quantile(val[boot].mean(1),[.025,.975])],4).tolist()
    delta=c.mean(1)-b.mean(1)
    single=c[:,0]-b[:,0]
    def sample():
        r=[]
        for _ in range(50):
            i=np.arange(L)
            r.extend(((c[i,rng.integers(4,size=(200,L))]-b[i,rng.integers(4,size=(200,L))])@(w*sign)/n).tolist())
        return np.round(np.quantile(r,[.025,.5,.975]),4).tolist()
    return dict(rows=L,families=n,delta=summ(delta),signed=summ(sign*delta),signed1=summ(sign*single),single_sim_q=sample(),single_tie=round(float(np.mean(single==0)),4),single_same=int(sum(single*sign>0)),single_opp=int(sum(single*sign<0)),sources=dict(Counter(x['source'] for x in rr)))
def matched(rr,tol=.05):
    # family- and depth-matched, same final Y. Compare a rise to a drop, diagnostic only.
    z=defaultdict(list)
    for x in rr:z[x['fam'],x['k'],x['Y']].append(x)
    pairs=defaultdict(list)
    for k,v in z.items():
        for a,b in combinations(v,2):
            if a['direction']*b['direction']>=0 or abs(np.exp(a['pre'])-np.exp(b['pre']))>tol:continue
            def val(x):return x['c']-x['b']
            score=(val(a)-val(b))*a['direction']
            pairs[k[0]].append([score.mean(),score[0]])
    v=np.stack([np.mean(r,axis=0) for r in pairs.values()])
    boot=np.random.default_rng(20261218).integers(len(v),size=(10000,len(v)))
    return (sum(map(len,pairs.values())),len(v),np.round([v.mean(0),*np.quantile(v[boot].mean(1),[.025,.975],axis=0)],4).tolist())
out={}
for k,z in [('all',rows),('no_mark',[x for x in rows if not x['drop']])]:
    for lab in [None,0,1]:
        v=z if lab==None else [x for x in z if x['Y']==lab]
        obj=out[f'{k}_{lab}']=stats(v)
        obj['matched']=matched(v)
        print(k,lab,obj)
(p/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
# Show both sides of the difference to avoid interpreting a relative gap as a positive gain.
def sides(rr,tol):
    z=defaultdict(list)
    for x in rr:z[x['fam'],x['k'],x['Y']].append(x)
    pairs=defaultdict(list)
    for (fam,k,y),v in z.items():
        for i,j in combinations(v,2):
            if i['direction']*j['direction']>=0 or abs(np.exp(i['pre'])-np.exp(j['pre']))>tol:continue
            up,down=(i,j) if i['direction']>0 else (j,i)
            vectors=[np.array([np.exp(x['pre']),x['b'].mean(),x['c'].mean(),x['c'].mean()-x['b'].mean()]) for x in [up,down]]
            pairs[fam].append(np.r_[*vectors,vectors[0][-1]-vectors[1][-1]])
    v=np.stack([np.mean(r,axis=0) for r in pairs.values()])
    boot=np.random.default_rng(20261218).integers(len(v),size=(10000,len(v)))
    return dict(pairs=sum(map(len,pairs.values())),families=len(v),metrics=np.round([v.mean(0),*np.quantile(v[boot].mean(1),[.025,.975],axis=0)],5).tolist())
side={}
for tol in [.025,.05,.1]:
    for y in [0,1]:
        r=sides([x for x in rows if x['Y']==y],tol)
        side[str((tol,y))]=r
        print('sides',tol,y,r['pairs'],r['families'],r['metrics'][0],r['metrics'][1][-1],r['metrics'][2][-1])
(p/'sides.json').write_text(json.dumps(side,indent=2)+'\n')
