"""Descriptive check, fixed SG16 replays. Does not fit a probe or run inference."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score

base = Path(__file__).resolve().parent
src = base.parent / 'commit_attention_20261218'
meta = {}
for i in range(4):
    with np.load(src/f'r{i}.npz') as z:
        for m in json.loads(str(z['meta'])):
            if m['step'] != 17 or not m['mc']:
                continue
            key = m['uid'], (m['i'] if m['t'] else -1), m['t']
            assert key not in meta
            meta[key] = m
rows = []
for r in map(json.loads,(src/'paths.jsonl').read_text().splitlines()):
    if r['T'] < 2:
        continue
    path = [meta[r['uid'], r['slot'] if t else -1, t] for t in range(r['T']+1)]
    probs = np.array([m['probs'] for m in path])
    assert np.max(abs(probs.sum(1)-1)) < 1e-5
    g = probs[:,r['gold']]
    assert np.allclose(g,r['p_gold']) and path[-1]['Y']==r['Y']
    m = g - np.delete(probs,r['gold'],axis=1).max(1)
    c = np.exp((probs*np.log(probs.clip(min=1e-30))).sum(1))
    readings = dict(G=g, M=m, P=probs.max(1), C=c, proxy=(1.5*g-1)*c+0.5*g)
    rows.append((r,readings))
assert len(rows)==129
families, idx=np.unique([r['family'] for r,_ in rows],return_inverse=True)
assert len(families)==43
sample_w=1/np.bincount(idx)[idx]
rng=np.random.default_rng(20261218)
bs=rng.integers(len(families),size=(10000,len(families)))
def weights(x):
    d=abs(np.diff(x))
    assert d.sum()>0
    return d/d.sum()
results={}
for k in rows[0][1]:
    x=np.array([s[k][1] for r,s in rows])
    data={}
    for y in ('stable1','Y'):
        data[y]=float(roc_auc_score([r[y] for r,s in rows],x,sample_weight=sample_w))
    pairs=[(weights(s['G']),weights(s[k])) for r,s in rows]
    data['mean_reallocated_share']=float(np.average([abs(a-b).sum()/2 for a,b in pairs],weights=sample_w))
    data['unique_peak_switches']=sum(int(a.argmax()!=b.argmax()) for a,b in pairs if (a==a.max()).sum()==(b==b.max()).sum()==1)
    data['ties']=sum(int((a==a.max()).sum()>1 or (b==b.max()).sum()>1) for a,b in pairs)
    results[k]=data
# Paired, cluster-resampled AUC difference for strict Y. Half weight on tied scores.
y=np.array([r['Y'] for r,s in rows])
def wins(k):
    x=np.array([s[k][1] for r,s in rows])
    return (np.sign(x[y==1,None]-x[None,y==0])+1)*.5
counts=np.array([np.bincount(v,minlength=len(families)) for v in bs])[:,idx]*sample_w
pos,neg=counts[:,y==1],counts[:,y==0]
den=pos.sum(1)*neg.sum(1)
assert min(den)>0
for k in ['M','proxy','P','C']:
    draws=((pos@(wins(k)-wins('G')))*neg).sum(1)/den
    results[k]['delta_Y_auc_vs_G_CI95']=np.quantile(draws,[.025,.975]).tolist()
print(json.dumps(dict(n=len(rows),families=len(families),cuts=sum(r['T'] for r,s in rows),results=results),indent=2))
