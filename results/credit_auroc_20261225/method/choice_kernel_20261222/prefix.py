"""Descriptive coverage of exactly repeated prediction contexts. No model calls."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import os,json
home=Path(os.environ['home'])
groups=[g for f in (home/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open())]
out={}
for name,part in [('sg9',lambda s:s==9),('sg10_16',lambda s:s>9)]:
    d=Counter()
    for g in groups:
        if not part(g['step']):continue
        d['groups']+=1
        seen=set()
        for row in g['rows']:
            d['tokens']+=len(row['b'])
            d['first_position']+=1
            assert row['b']==sorted(row['b']) and max(row['c'])<min(row['b'])
        for i,j in combinations(range(8),2):
            a,b=[g['rows'][k] for k in [i,j]]
            pre=lambda r:r['req'][:min(r['b'])]
            coords=lambda r:[r['req'][k] for k in r['b']]
            same=pre(a)==pre(b)
            for key in ['all']+(['mixed'] if g['y'][i]!=g['y'][j] else []):
                d[key]+=1
                if same:
                    d[key+'_same_prefix']+=1
                    if coords(a)!=coords(b):
                        d[key+'_same_prefix_different_bbox']+=1
                        seen.add(key)
        for key in seen:d[key+'_supported_groups']+=1
    out[name]=dict(d)
    for key in ['all','mixed']:
        for label in ['_same_prefix','_same_prefix_different_bbox','_supported_groups']:
            out[name].setdefault(key+label,0)
print(out)
Path('receipts/prefix.json').write_text(json.dumps(out,indent=2))
