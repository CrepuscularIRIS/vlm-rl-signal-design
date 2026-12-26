"""Count within-history variation in whether a successful suffix obtains new images."""
from pathlib import Path
import json
from collections import defaultdict,Counter
P=Path(__file__).resolve().parent
D=P.parent/'state_bank_20261218/bank'
p=defaultdict(dict)
for x,y in zip(*[map(json.loads,(D/f'{k}.jsonl').open()) for k in ('state','labels')],strict=True):
    assert x['key']==y['key']
    if x['split']!='panel' or x['readout'] not in ('SFT','B','SG16'):continue
    assert x['budget']==4 and x['depth']==1 and x['temperature']==.7 and len(y['draws'])==8
    assert x['readout'] not in p[x['family']]
    p[x['family']][x['readout']]=(x,y)
assert len(p)==152
out={}
for scope,num in [('all',152),('sft_force_zero',62),('sft_opportunity',27)]:
    out[scope]={}
    for tag in ['B','SG16']:
        c=Counter()
        for r in p.values():
            assert len(r)==3 and len({(x['uid'],x['prefix'],x['bench']) for x,y in r.values()})==1
            s=r['SFT'][1]
            assert len(s['force'])==4
            if scope!='all' and sum(s['force']): continue
            if scope=='sft_opportunity' and len({z for n,z in s['draws'] if n>0})<2:continue
            d=r[tag][1]['draws']
            assert all(n in range(5) and z in [0,1] for n,z in d)
            n0=sum(z for n,z in d if n==0)
            n1=sum(z for n,z in d if n>0)
            c.update(n=1,both=int(n0>0 and n1>0),only_continue=int(n0==0 and n1>0),
                     only_direct=int(n0>0 and n1==0),none=int(n0==0 and n1==0),
                     cost_varies=int(len({n for n,z in d if z})>1),continued_success=n1,
                     direct_success=n0,mixed=int(0<n1+n0<8))
        assert c['n']==num==sum(c[k] for k in ['both','only_continue','only_direct','none'])
        out[scope][tag]=c
(P/'adherence_supply.json').write_text(json.dumps(out,indent=2)+'\n')
