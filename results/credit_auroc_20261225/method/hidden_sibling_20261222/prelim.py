import analysis as a
import json
from pathlib import Path
from extra import extra
a.base=Path('preview')
prev={x['index']:x for x in map(json.loads,open('../visual_sibling_20261222/receipts/kernels.jsonl')) if x['panel']=='sg' and min(x['y'])>=0}
xs=list(map(json.loads,open('preview/sg9.jsonl')))
assert len(xs)==105
data=[(x,prev[x['index']]) for x in xs]
r=a.report('sg9',data)
print(r['source'],r['scores'])
print(extra(data)['family_stats'])
print('check',max(v[3] for x in xs for v in x['checks']),max(x['root_error'] for x in xs))
