"""Independently cross-check all lengths, splits, scores and concordance."""
from data import *
import csv,hashlib
def verify():
    expected={}
    for rank in range(4):
        z=np.load(base.parent/f'horizon_g8_20261218/r{rank}.npz')
        for row in json.loads(str(z['meta'])):
            if row['i']==-1:
                assert row['uid'] not in expected
                expected[row['uid']]=(row['step'],row['counts'],row['family'])
    assert len(expected)==576
    cases,att,time=load()
    states=set()
    for r in cases:
        k=(r['uid'],r['i'],r['t'])
        assert k not in states;states.add(k)
        s,t,f=expected[r['uid']]
        assert s==r['step'] and f==r['family'] and t[r['i']]==r['T']
    pred=list(csv.DictReader((base/'pair_scores.csv').open()))
    scores=np.load(base/'pair_weights.npz')
    test=[v for v in pred if v['step']=='17']
    assert len(pred)==1462 and len(test)==172
    assert not {x['family'] for x in test}&{x['family'] for x in pred if x['step']!='17'}
    d=json.loads((base/'paired.json').read_text())
    within=defaultdict(list)
    for v in test:within[v['uid']].append(v)
    for key in ('A','HA','H','rowA','rowHA','T','M','HBA'):
        acc=defaultdict(list)
        for u,rows in within.items():
            for i,j in itertools.combinations(rows,2):
                if i['Y']==j['Y']:continue
                w,l=(i,j) if float(i['Y']) else (j,i)
                diff=float(w[key])-float(l[key])
                acc[w['family']].append(1. if diff>0 else .5 if diff==0 else 0.)
                if key=='A':
                    def a(r):return att[u,int(r['slot'])][1][:,:,0,:].astype(float).reshape(-1)
                    assert np.isclose(diff,scores[key]@(a(w)-a(l)),atol=1e-6)
        assert len(acc)==22 and sum(map(len,acc.values()))==124
        assert np.isclose(d['holdout'][key]['paired'][0],np.mean([np.mean(v) for v in acc.values()]))
    paths=list(map(json.loads,(base/'paths.jsonl').open()))
    mcuids={m['uid'] for m in cases if m['t']==0}
    wanted={(u,i) for u in mcuids for i,n in enumerate(expected[u][1]) if n>0}
    assert len(mcuids)==56 and {(r['uid'],r['slot']) for r in paths}==wanted
    for r in paths:
        assert len(r['top'])==r['T']+1
        good=[k for k,t in enumerate(r['top']) if t==r['gold']]
        assert r['first']==(good[0] if good else None)
        assert r['revert']==int(bool(good) and len(good)!=r['T']+1-good[0])
    print('PASS',len(pred),'paired training and test rows;',len(test),'held-out rows; 124 discordant pairs / 22 families')
    print('PASS',len(paths),'full MC paths after at least one crop;',len(mcuids),'root questions;',len(states),'replayed positions')
    print('PASS frozen readouts, counts and image families, pairing, weight replay, commitment indices')
if __name__=='__main__':verify()
