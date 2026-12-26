"""Independent checks of row coverage, old/new readouts, and held-out estimates."""
import json
import numpy as np
from collections import Counter,defaultdict
from pathlib import Path
from horizon import predict
here=Path(__file__).resolve().parent
m=json.loads((here/'metrics.json').read_text())
root={};extra=set()
for i in range(4):
    a=np.load(here/f'r{i}.npz')
    for r,h in zip(json.loads(str(a['meta'])),a['h'],strict=True):
        if r['i']==-1:
            assert len(r['counts'])==8
            root[r['uid']]=r,h
        else:
            assert r['counts'][r['i']]>=2 and r['step'] in (15,16)
            extra.add((r['uid'],r['i']))
assert len(root)==576
assert Counter(r['step'] for r,h in root.values())=={15:256,16:256,17:64}
assert len(extra)==sum(r['drops']['eligible'] for r in m['rank'])
b=here.parent/'state_bank_20261218/bank'
load=lambda p:[json.loads(s) for s in p.open()]
pred=load(here/'predictions.jsonl')
s=load(b/'state.jsonl')
t=load(b/'labels.jsonl')
data=np.load(b/'hidden.npz')
seen={x['key']:i for i,x in enumerate(s)}
assert len(seen)==len(s)
hz=predict(data['H'],'after_first')
old=np.load(here.parent/'horizon_check_20261218/more_cost_H.npy')
oldhat=np.clip(data['H'].astype(float)@old[1:]+old[0],1,4)
seen_pred=set();stats=defaultdict(lambda:defaultdict(list))
for row in pred:
    k=row['key'];part=row['split']
    assert k not in seen_pred
    seen_pred.add(k)
    if part=='root':
        r,h=root[k]
        assert r['step']==17
        assert abs(predict(h,'root')-row['g8'])<1e-9
        fam=r['family'];y=np.mean(r['counts'])
    else:
        i=seen[k];fam=s[i]['family']
        assert s[i]['split']!='fit' and s[i]['readout']==('SG16' if part=='natural' else part)
        assert abs(hz[i]-row['g8'])<1e-9 and abs(oldhat[i]-row['g2'])<1e-9
        y=t[i]['N'] if part=='natural' else np.mean([n for n,_ in t[i]['draws'] if n>0])
    assert np.isclose(y,row['target']) and np.isfinite(y)
    stats[part][fam].append([(row[j]-y)**2 for j in ('g2','g8')])
assert {k:sum(map(len,v.values())) for k,v in stats.items()}==dict(root=64,natural=172,SG16=119,SFT=126,A=130,B=124)
for k,g in stats.items():
    e=np.mean([np.mean(grp,axis=0) for grp in g.values()],axis=0)
    assert np.allclose(e,[m[k]['mse'][j] for j in ('g2','g8')],atol=1e-10,rtol=0)
for h,stage in [(np.array([1.]),'root'),(np.zeros(2560),'other'),(np.full(2560,np.nan),'after_first')]:
    try:predict(h,stage)
    except ValueError:continue
    raise AssertionError
print('OK',len(pred),'held-out predictions;',len(root),'groups;',len(extra),'added states; all six paired MSE tables agree')
