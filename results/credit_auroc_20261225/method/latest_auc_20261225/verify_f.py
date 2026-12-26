import json,glob
from pathlib import Path
from collections import Counter
import pandas as pd
seen={}
c=Counter()
for f in Path('records/expanded').glob('*.json'):
 for z in json.load(open(f))['items']:
  for side,l in z['answers'].items():
   for y in l:
    assert y['nimg']==2 and y['seed'] not in seen
    seen[y['seed']]=y['Y']
    c[(side,y['valid'])]+=1
assert len(seen)==948*8
diff=Counter()
for name in ['rank','within']:
 for f in Path('../../ideaspark_run/condition-continue-credit/signal_search_'+name+'_20261210/expanded').glob('*.json'):
  for z in json.load(open(f))['items']:
   for side,l in z['answers'].items():
    for y in l:
     if y['seed'] not in seen:continue
     new=seen.pop(y['seed']);key='unchanged' if z['k']==2 and side=='pre' else 'affected'
     diff[(key,'n')]+=1;diff[(key,'flips')]+=int(y['Y']!=new)
     diff[(key,'old')]+=int(y['Y']);diff[(key,'new')]+=int(new)
assert not seen
print(c,diff)
