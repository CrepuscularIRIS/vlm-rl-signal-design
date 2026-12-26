"""Read existing model outputs only. No learned score, training or new rollout."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent
D=P.parents[1]/"ideaspark_run/condition-continue-credit"
Q=D/"three_questions_20261213"
F=D/"behavior_testbed/r51_four_state_20261203"
def read(f): return json.loads(f.read_text())
words=['commit','locate','re_examine','fallback']
def probs(r):
    x=np.array([r['route'][' '+a] for a in words])
    assert np.isfinite(x).all()
    p=np.exp(x-x.max())
    return p/p.sum()
def paired():
    rows=[]
    for q in read(Q/'panel.json'):
        if not q.get('miss'):continue
        r=read(Q/'receipt'/'rows'/(q['uid']+'.json'))
        assert r['uid']==q['uid'] and r['sizes']['target']==r['sizes']['miss']
        assert all(r['boxes'][k]==q[k] for k in ['target','miss'])
        a,b=[probs(r['probes'][k]) for k in ['target','miss']]
        tv=abs(a-b).sum()/2
        binary=abs(a[0]-b[0])
        joint=np.minimum(a[1:].sum(),b[1:].sum())
        mix=abs(a[1:]/a[1:].sum()-b[1:]/b[1:].sum()).sum()/2
        assert -1.e-12 <= tv-binary <= joint+1.e-12
        rows.append((q['bench'],r['sha'],[a[0]>b[0],tv,binary,tv-binary,mix,joint*mix,*a,*b]))
    metrics=['commit_rises','TV4','TV_binary','TV_lost','TV_given_continue','TV_given_continue_weighted_by_min_continue']+[k+w for k in ['hit_','miss_'] for w in words]
    def describe(s):
        f,idx=np.unique([r[1] for r in s],return_inverse=True)
        v=np.array([r[2] for r in s]); m=len(f)
        rng=np.random.default_rng(20261218)
        replicates=[]
        for _ in range(50):
            w=rng.multinomial(m,np.full(m,1/m),size=200)[:,idx]
            replicates.append(w@v/w.sum(axis=1,keepdims=True))
        values=np.stack([v.mean(0),*np.quantile(np.vstack(replicates),[.025,.975],axis=0)],axis=1)
        return dict(n=len(s),families=m,estimate_lo_hi=dict(zip(metrics,values.tolist())))
    assert len(rows)==555 and sum(int(r[2][0]) for r in rows)==508
    return {'all':describe(rows),**{b:describe([r for r in rows if r[0]==b]) for b in sorted(set(r[0] for r in rows))}}
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def portion(a,b):
    return area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])/area(a)
def natural():
    panel={q['uid']:q for q in read(F/'panel.json')}
    data={}
    for model in ['SFT','Standard','R51']:
        rs=list(map(json.loads,(F/'results'/f'{model}_B5.jsonl').read_text().splitlines()))
        per={}
        for arm in 'CBMT':
            rows=[r for r in rs if r['arm']==arm]
            assert len(rows)==96==len({(r['uid'],r['rep']) for r in rows})
            tally=Counter()
            byword={}
            for r in rows:
                q=panel[r['uid']]
                w=r['turns'][0]['parsed']['behavior']
                assert w in words and r['views'][1]['box']==q['states'][arm][1]['box']
                obs=r['turns'][0].get('executed_view')
                cnt=Counter(n=1,Y=r['Y'],valid=int(r['valid']),crops=r['delivered_new_crops'])
                if obs:
                    assert obs=='observation_2' and r['receipts'][0]['box_abs']==r['views'][2]['box']
                    box=r['views'][2]['box']
                    old=r['views'][1]['box']
                    cnt.update(delivered=1,within=int(portion(box,old)==1),disjoint=int(portion(box,old)==0),
                               share_inside_old=portion(box,old),touch_focus=int(portion(box,q['focus'])>0))
                byword.setdefault(w,Counter()).update(cnt);tally.update(cnt)
            per[arm]=dict(total=tally,words=byword)
        data[model]=per
    return data
if __name__=='__main__':
    result=dict(paired=paired(),natural=natural())
    (P/'counts.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for b,a in result['paired'].items():print(b,[(k,round(v[0],3)) for k,v in a['estimate_lo_hi'].items()])
    for m,a in result['natural'].items():
        for arm,v in a.items():print(m,arm,v['total'],v['words'].get('fallback'))
