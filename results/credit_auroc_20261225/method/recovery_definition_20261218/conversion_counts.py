"""Read only the archived 120 multiple-choice prefixes. No fit or policy update."""
import json
from collections import Counter
from pathlib import Path
out=Path(__file__).resolve().parent
bank=out.parent/'state_bank_20261218/bank'
panels={'B':{},'SG16':{}}
for x,y in zip(*[map(json.loads,(bank/k).open()) for k in ('state.jsonl','labels.jsonl')],strict=True):
    assert x['key']==y['key']
    tag=x['readout']
    if tag not in panels or x['split']!='panel' or not x['mc']:continue
    assert x['budget']==4 and x['depth']==1 and x['temperature']==.7
    assert x['family'] not in panels[tag] and len(y['draws'])==8
    assert all(z in (0,1) and n in range(5) for n,z in y['draws'])
    assert tag!='B' or len(y['force'])==4
    panels[tag][x['family']]=(x,y)
assert len(panels['B'])==120 and panels['B'].keys()==panels['SG16'].keys()
for f in panels['B']:
    assert len({(p[f][0]['uid'],p[f][0]['prefix']) for p in panels.values()})==1
results={}
for tag,rows in panels.items():
    result=results[tag]={}
    for lo,hi in [(0,.7),(.7,1.01),(.9,1.01)]:
        subset=[(x,y) for x,y in rows.values() if lo<=x['gold']<hi]
        hist=Counter(sum(z for n,z in y['draws']) for x,y in subset)
        assert sum(hist.values())==len(subset)
        result[str(lo)]={'n':len(subset),'correct':sum(k*v for k,v in hist.items()),'natural_k8_histogram':[hist[k] for k in range(9)],'sources':dict(Counter(x['bench'] for x,y in subset))}
        if tag=='B':
            result[str(lo)]['force_correct']=sum(sum(y['force']) for x,y in subset)
            result[str(lo)]['force_ge3']=sum(sum(y['force'])>=3 for x,y in subset)
results['illustration']=[dict(uid=x['uid'],G=x['gold'],F4=y['force'],K8=y['draws']) for x,y in panels['B'].values() if x['uid']=='treebench:186']
(out/'conversion_counts.json').write_text(json.dumps(results,indent=2)+'\n')
