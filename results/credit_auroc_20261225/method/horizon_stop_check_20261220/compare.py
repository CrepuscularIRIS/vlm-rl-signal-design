"""Descriptive replay of existing first-crop F4 scores. No fitting or policy changes."""
import csv
import json
from pathlib import Path
import numpy as np
src=Path(__file__).resolve().parent.parent/'probe_suite_20261218'
data=list(map(json.loads,(src/'scores.jsonl').read_text().splitlines()))
with (src/'metrics.csv').open() as f:
    published={r['panel']:float(r['AUROC']) for r in csv.DictReader(f)
               if r['task']=='evidence' and r['probe']=='rawG'}
for tag in ('SFT','A','B'):
    b=sorted((q for q in data if q['model']==tag),key=lambda q:q['family'])
    size=len(b)
    assert len({q['family'] for q in b})==size==152
    assert all(len(q['forced'])==4 and len(q['actual'])==8 for q in b)
    y=np.array([sum(q['forced']) for q in b])
    weights=np.vstack((np.ones((1,size)),np.random.default_rng(20261220).multinomial(size,[1/size]*size,10000)))
    def auc(x):
        # Weighted Mann-Whitney on all four trials. Sample whole families, give ties half credit.
        order=np.argsort(x)
        starts=np.flatnonzero(np.r_[True,np.diff(x[order])!=0])
        pos=np.add.reduceat((weights*y)[:,order],starts,axis=1)
        neg=np.add.reduceat((weights*(4-y))[:,order],starts,axis=1)
        return (pos*(neg.cumsum(axis=1)-.5*neg)).sum(axis=1)/pos.sum(axis=1)/neg.sum(axis=1)
    h=-np.array([q['R'] for q in b])
    g=np.array([q['gold'] for q in b])
    uh,ug=auc(h),auc(g)
    assert abs(ug[0]-published[tag])<1e-10
    print(tag,'paired F4 AUROC and 95% bootstrap CI')
    for name,t in [('negative Horizon',uh),('raw Gold',ug),('Gold minus negative Horizon',ug-uh)]:
        print(name, np.round(np.r_[t[0],np.quantile(t[1:],[.025,.975])],5))
    for name,x in [('negative Horizon',h),('raw Gold',g)]:
        sel=np.argsort(x)[-30:]
        assert (x>=x[sel[0]]).sum()==30
        print(name,'top30 F4 correct /120', y[sel].sum(),'families 0/4',sum(y[sel]==0))
    # Suffix group all-correct is a different cohort from a training G8 group.
    hits=np.array([sum(t[1] for t in q['actual'])==8 for q in b])
    print('K8 all correct families',hits.sum(),'F4 below 4/4',sum(y[hits]<4),'F4 correct',y[hits].sum(),'/',4*hits.sum())
