"""Check historical candidate availability only. No model calls or selection by reward."""
import csv
import json
from pathlib import Path
from collections import Counter
base = Path(__file__).resolve().parent
root = base.parents[2] / 'ideaspark_run/condition-continue-credit'
src = root / 'locate_evidence_20261216'
def read(name):
    with (src/name).open() as f:
        return list(csv.DictReader(f))
data = read('evidence.csv')
moves = {(x['uid'],x['rep']):x for x in data}
assert len(moves)==len(data)==216
with (root/'b_rc_training_20261206/receipts/headerfix1/step16/eval/baselines/B.jsonl').open() as f:
    logs = {(x['uid'],str(x['rep'])):x for x in map(json.loads,f) if x['arm']=='K'}
pairs = []
for r in read('medpact_reference/pairs.csv'):
    u,i,j=r['uid'],r['i'],r['j']
    a,b=moves[u,i],moves[u,j]
    assert a['prefix']==b['prefix'] and a['sha']==b['sha']==r['sha']
    if not (a['src']==b['src']=='original_image' and json.loads(a['box'])!=json.loads(b['box'])):
        continue
    for x in (a,b):
        log=logs[u,x['rep']]
        assert log['prefix']==x['prefix'] and log['boxes'][1]==json.loads(x['box'])
        assert log['turns'][0]['parsed']['source']=='original_image'
    pairs.append(dict(uid=u,sha=a['sha'],prefix=a['prefix'],rep1=i,rep2=j,box1=a['box'],box2=b['box']))
assert len({(x['uid'],*sorted((x['rep1'],x['rep2']))) for x in pairs})==len(pairs)==303
assert len({x['sha'] for x in pairs})==37
print('distinct actions',len({(r['uid'],r[k]) for r in pairs for k in ('rep1','rep2')}))
print('per family pair count',Counter(Counter(x['sha'] for x in pairs).values()))
ties=[x for x in pairs if moves[x['uid'],x['rep1']]['post']==moves[x['uid'],x['rep2']]['post']]
print('historical F4 ties',len(ties),'families with a difference',len({r['sha'] for r in pairs if r not in ties}))
with (base/'candidate_pairs.csv').open('w') as f:
    out=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(pairs)
