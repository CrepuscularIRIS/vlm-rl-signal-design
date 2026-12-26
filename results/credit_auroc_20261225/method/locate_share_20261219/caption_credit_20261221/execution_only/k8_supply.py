"""Count possible pairs before checking Caption boundaries, token IDs and Gold."""
from pathlib import Path
import json
here=Path(__file__).resolve().parent
root=here.parents[3]
d=root/'ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1'
p=d/'recovery16'
def read(path):
    return json.loads(path.read_text())
b={(r['uid'],r['rep']):r for r in map(json.loads,(p/'refs/sc_ab_20261204T164351Z/eval16/results/B.jsonl').open()) if r['arm']=='K'}
s={}
for file in (p/'eval16/eval16/SGStep16').glob('*.json'):
    x=read(file)
    for r in x['draws']:
        key=(x['uid'],r['draw'])
        assert key not in s and r['scope']=='K'
        s[key]=r
uids=sorted({u for u,i in b})
assert len(uids)==152 and s.keys()==b.keys()=={(u,i) for u in uids for i in range(8)}
for k in b:
    assert b[k]['prefix']==s[k]['prefix'] and b[k]['boxes'][0]==s[k]['boxes'][0]
    for data in [b,s]:
        assert len(data[k]['boxes'])==data[k]['new_crops']+1 and data[k]['Y'] in (0,1)
def table(data,require_action):
    groups=[]
    for u in uids:
        assert len({data[u,i]['prefix'] for i in range(8)})==1
        groups.append([data[u,i]['Y'] for i in range(8) if not require_action or data[u,i]['new_crops']>0])
    return dict(families=sum(bool(x) for x in groups),rows=sum(map(len,groups)),mixed=sum(len(set(x))>1 for x in groups),
                pairs=sum(sum(x)*(len(x)-sum(x)) for x in groups))
out={arm:dict(all=table(data,False),continued=table(data,True)) for arm,data in [('B16',b),('SG16',s)]}
a=read(root/'method/action_gold_step8_20261221/action_gold_b0_20261221_v1/ActionStep8_B11.json')
ref=read(d/'B16_B11.json')
assert len(a)==1000 and set(a)==set(ref) and all(a[u]['benchmark']==ref[u]['benchmark'] for u in a)
out['B11_panel']={label:dict(correct=sum(r['correct'] for r in panel.values()),crops=sum(r['crops'] for r in panel.values()),sixth=sum(r['crops']>=6 for r in panel.values())) for label,panel in [('B0@16',ref),('A@8',a)]}
print(json.dumps(out,indent=2))
