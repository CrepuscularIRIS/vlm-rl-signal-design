"""Re-read saved final option probabilities. Compare to separate same-history forced answers."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from scipy.special import softmax,entr
base=Path(__file__).resolve().parent.parent/'gold_paths_20261219'
tab=pd.read_csv(base/'three_arm.csv').sort_values(['bench','uid','arm']).reset_index(drop=True)
assert len(tab)==96 and tab.family.nunique()==32 and tab.groupby('bench').uid.nunique().eq(16).all()
assert tab.groupby('uid').arm.nunique().eq(3).all() and (tab.family.to_numpy().reshape(-1,3)==tab.family.to_numpy()[::3,None]).all()
rng=np.random.default_rng(20261219)
idx=((rng.integers(0,16,(3000,2,16))+np.array([0,16])[None,:,None]).reshape(-1,32,1)*3+np.arange(3)).reshape(-1,96)
def rho(x,y):
    a,b=[rankdata(v,axis=-1) for v in (x,y)]
    a-=a.mean(axis=-1,keepdims=True);b-=b.mean(axis=-1,keepdims=True)
    with np.errstate(invalid='ignore'):
        return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
allrows={}
for f in sorted((base/'receipt_gold').glob('*.jsonl')):
    for r in map(json.loads,f.open()):
        key=r['arm'],r['uid'],r['variant']
        assert key not in allrows
        allrows[key]=r
for view in ['raw','neutral']:
    rows=[]
    for r in tab.itertuples():
        x=allrows[r.arm,r.uid,view]
        assert x['pixel']==allrows[r.arm,r.uid,'raw']['pixel']
        p=np.array(x['probs'])
        assert np.allclose(p,softmax(x['logits']),rtol=0,atol=1e-12)
        g=p[x['options'].index(r.ref)]
        assert abs(g-(r.rlast if view=='raw' else r.mlast))<1e-12
        c=np.exp(-entr(p).sum())
        rows.append([g,c,(1.5*g-1)*c+0.5*g])
    y=tab['F'+view].to_numpy()/4
    print(view,'F4 mean',y.mean())
    for name,s in zip(('Gold','C','proxy'),np.array(rows).T):
        corr=rho(s,y)
        boot=rho(s[idx],y[idx])
        if name=='Gold': original,bs=corr,boot
        print(name,'rho',round(corr,4),'95%',np.nanquantile(boot,[.025,.975]).round(4),'delta from Gold',round(corr-original,4),np.nanquantile(boot-bs,[.025,.975]).round(4))
