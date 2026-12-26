"""Offline viewer and paired transfer counts."""
from pathlib import Path
import json, gzip
from collections import Counter
here=Path(__file__).resolve().parent
data=[]; swap=Counter()
for x in map(json.loads,gzip.open(here/'paths.jsonl.gz')):
    if x['step']>1 and x['group']=='mix_loss':
        for j,labels in x['windows']:
            if 'added' not in labels:continue
            key=' → '.join(''.join('+' if a>0 else '−' for a in x['adv'][k][j-1:j+1]) for k in ['K0','K1'])
            swap[key]+=1
            x['labels'].append(key)
    if not x['labels']:continue
    for k in ['adv','raw']:
        x[k]={a:[round(v,6) for v in b] for a,b in x[k].items()}
    x['g']=[round(v,6) for v in x['g']]
    data.append(x)
assert sum(swap.values())==616 and len(data)==35115
(here/'swap.json').write_text(json.dumps(swap,ensure_ascii=False,indent=2))
samples=json.load(gzip.open(here/'examples.json.gz'))
samples.sort(key=lambda r:r['uid']!='o3bench:128')
data.sort(key=lambda r:(r['qid']!='P2:zwz2:zwz2_18041' or r['row']!=141))
s=(here/'template.html').read_text()
def js(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
(here/'viewer.html').write_text(s.replace('/*TRAINS*/',js(data)).replace('/*CASES*/',js(samples)))
