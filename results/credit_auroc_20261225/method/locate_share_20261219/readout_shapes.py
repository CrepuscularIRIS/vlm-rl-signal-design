"""Descriptive replay only. No policy or outcome evaluation. Run with Python 3."""
from collections import Counter, defaultdict
from itertools import groupby
from math import log, fsum, sqrt, ulp
import json
from pathlib import Path
archive = Path(__file__).resolve().parents[2] / "ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw/formal_v1_grpo"
path, = archive.glob("signed*/cost_rollouts.jsonl")
shapes = {"prob":lambda p:p, "sqrt":sqrt, "quadratic":lambda p:p*(2-p), "middle":lambda p:p*p*(3-2*p), "log":log}
def zscore(ds):
    mu = fsum(ds)/len(ds)
    sd = sqrt(fsum((x-mu)**2 for x in ds)/len(ds))
    return [max(-5.,min(5.,(x-mu)/(sd+1e-6))) if abs(x-mu)>4*ulp(1.) else 0 for x in ds]
stats=defaultdict(Counter)
with path.open() as f:
    for _,group in groupby(map(json.loads,f),key=lambda x:(x['step'],x['qid'])):
        rows=list(group)
        assert len(rows)==8
        rows=[x for x in rows if x.get("fw")]
        if not rows:continue
        assert len({x['kind'] for x in rows})==1
        kind=rows[0]['kind']
        pairs=[(a,b,x['fw']['base']) for x in rows for a,b in zip(x['fw']['gold'],x['fw']['gold'][1:])]
        assert all(0<a<=1 and 0<b<=1 for a,b,_ in pairs)
        for name,fn in shapes.items():
            z=zscore([fn(b)-fn(a) for a,b,_ in pairs])
            if name=='prob': baseline=z
            c=stats[kind,name]
            for (a,b,base),v,old in zip(pairs,z,baseline):
                c['calls']+=1
                c['abs']+=abs(v)
                c['low']+=a<.1
                c['low_abs']+=abs(v)*(a<.1)
                c['proc_flip']+=v*old<0
                c['combined_flip']+=(base+v)*(base+old)<0
                c['diff']+=abs(v-old)
                c['both_low']+=max(a,b)<.1
                c['both_abs']+=abs(v)*(max(a,b)<.1)
assert sum(c['calls'] for (k,n),c in stats.items() if n=='prob')==195389
def report(c):
    return dict(calls=c['calls'],both_low=c['both_low'],both_low_abs_pct=round(100*c['both_abs']/c['abs'],3),proc_flip=c['proc_flip'],combined_flip=c['combined_flip'],mean_abs_diff=round(c['diff']/c['calls'],4))
print(json.dumps({k:{n:report(stats['G2',n]+stats['G4',n] if k=='all' else stats[k,n]) for n in shapes} for k in ['all','G2','G4']},indent=2))
