"""Offline diagnostic only. Retain identical support for all predictor comparisons."""
from pathlib import Path
import json,numpy as np
from collections import Counter
base=Path(__file__).resolve().parent/'bank'
def load(name):return [json.loads(s) for s in (base/(name+'.jsonl')).open()]
state,label,pred=map(load,['state','labels','probe'])
assert all(a['key']==b['key']==c['key'] for a,b,c in zip(state,label,pred,strict=True))
m=json.loads((base/'manifest.json').read_text())
def target(row,which):
    if which=='answer_Y':
        if row['draws'] is None:return row['Y'] if row['S']==1 else None
        return np.mean(row['force']) if row['force'] else None
    draws=row['draws'] or [[row['N'],row['Y']]]
    vals=[dict(more_Y=y,more_cost=n,one_more=n==1,one_more_correct=n==1 and y==1)[which] for n,y in draws if n>0]
    return np.mean(vals) if vals else None
def compare(ix,name):
    pairs=[(i,target(label[i],name)) for i in ix]
    good=[(i,t) for i,t in pairs if t is not None]
    if not good:return
    idx,y=map(np.array,zip(*good))
    family=np.array([state[i]['family'] for i in idx])
    f,inv=np.unique(family,return_inverse=True)
    def agg(a):return np.bincount(inv,weights=a)/np.bincount(inv)
    values={k:np.array([pred[i][name+'__'+k] for i in idx]) for k in m['models']}
    if name=='answer_Y':
        values.update(gold=np.array([state[i]['gold'] for i in idx]),p_stop=np.array([state[i]['p_stop'] for i in idx]))
    e={k:agg((v-y)**2) for k,v in values.items()}
    bs=np.random.default_rng(20261218).integers(len(f),size=(10000,len(f)))
    def ci(d):return [d.mean(),*np.quantile(d[bs].mean(1),[.025,.975])]
    pairs=[('BLPH','BLP'),('BGLPH','BGLP'),('BGLP','BLP'),('BLPD','BLP')]
    if name=='answer_Y':pairs.append(('BGLP','p_stop'))
    return dict(n=len(y),families=len(f),sources=dict(Counter(state[i]['bench'] for i in idx)),truth=agg(y).mean(),mse={k:v.mean() for k,v in e.items()},diff={a+'-'+b:ci(e[a]-e[b]) for a,b in pairs})
res={}
for tag in ['natural','SFT','A','B','SG16']:
    ix=[i for i,a in enumerate(state) if (a['split']=='natural' if tag=='natural' else a['split']=='panel' and a['readout']==tag)]
    res[tag]={}
    for k in ['answer_Y','more_Y','more_cost','one_more','one_more_correct']:
        r=compare(ix,k)
        if not r:continue
        res[tag][k]=r
        print(tag,k,r['n'],r['families'],round(r['truth'],3),np.round([r['mse'][j] for j in ['BLP','BLPH','BGLP','BGLPH']],4),np.round(r['diff']['BGLPH-BGLP'],4))
Path(__file__).with_name('metrics.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
