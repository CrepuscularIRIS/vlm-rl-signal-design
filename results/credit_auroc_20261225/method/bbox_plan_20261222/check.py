import json,os
from pathlib import Path
from build import variants
home=Path(os.environ['home'])
groups=[r for f in (home/'panel').glob('panel?.jsonl') for r in map(json.loads,f.open())]
assert len(groups)==len(set(g['index'] for g in groups))==787
for g in groups:
    x=list(variants(g['rows']))
    for j in range(8):
        assert x[j][0]==g['rows'][j]['req'][:max(g['rows'][j]['b'])+1]
    for j in [0,1]:
        s=x[8+j*8:16+j*8]
        assert len(set(tuple(t[:min(b)]) for t,b,a in s))==1
        assert s[j]==x[j]
print(len(groups),'groups passed',len(groups)*32,'fixed requests')
from decimal import Decimal
def numbers(v):
    req,idx,starts=v
    return [Decimal(''.join('.' if req[j]==13 else str(req[j]-15) for j in idx if k<=j<e)) for k,e in zip(starts,starts[1:]+[len(req)])]
for g in groups:
    x=list(variants(g['rows']))
    assert len(x)==32
    for j in range(8):
        assert numbers(x[j])==numbers(x[j+24])
print('canonical decimals preserved exactly')
