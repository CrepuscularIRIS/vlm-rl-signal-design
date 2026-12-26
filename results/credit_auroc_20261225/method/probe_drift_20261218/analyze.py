"""Frozen transfer: no evaluation family is ever used to fit, normalize or tune."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import softmax,logsumexp,xlogy
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def read(base,i):
    with np.load(base/f'r{i}.npz') as z:
        m=json.loads(str(z['meta']))
        if base==Path('.'):print('read',i,len(m),round(float(z['seconds']),1),round(float(z['peak'])/2**30,2))
        return list(zip(m,z['h'],strict=True))
old=sum((read(Path('../sg16_internal_readout_20261218'),i) for i in range(4)),[])
cal=[r for r in old if r[0]['step'] in [15,16]]
pre={r[0]['uid']:r for r in old if r[0]['step']==0}
tags=['SFT','A','B','SG16']
vs={k:read(Path('.'),i) for i,k in enumerate(tags)}
for tag,data in vs.items():
    assert len(data)==len(pre)==len(set(r[0]['family'] for r in data))==152
    for x,v in data:
        y,u=pre[x['uid']]
        assert x['tag']==tag and all(x[k]==y[k] for k in ('prefix','family','mc','length','vis'))
        if tag=='SG16':assert all(x[k]==y[k] for k in ('Y','N','S')) and np.allclose(u,v,atol=1e-5)
        assert x['N']==np.mean(x['counts'])
    assert [x['uid'] for x,v in data]==[x['uid'] for x,v in vs['SFT']]
    print('controls',tag,[x['control'] for x,v in data if 'control' in x])
m,h=zip(*(cal+sum(vs.values(),[])))
def col(k):return np.array([x[k] for x in m])
h=np.asarray(h,float)
train=col('step')>0
fam=col('family')
assert not set(fam[train])&set(fam[~train])
print('train',train.sum(),len(set(fam[train])))
lp=col('lp')
P=softmax(lp/np.where(train[:,None],1.,.7),axis=1)
ps=P[:,3:].sum(1)
feat={'B':np.column_stack([col('mc'),col('length'),col('vis')]),'L':lp-lp.mean(1,keepdims=True),'P':P,'H':h[:,1],'D':h[:,0],'G':col('G')[:,None]}
t=np.stack([col(k) for k in ['Y','S','N']],1)
def regress(mask,names):
    cnt=Counter(fam[mask])
    w=[1/cnt[f] for f in fam[mask]]
    X={}
    for k,v in feat.items():
        x=StandardScaler().fit(v[mask],sample_weight=w).transform(v)
        X[k]=x/np.sqrt(np.average((x[mask]**2).sum(1),weights=w))
    out={}
    for name in names:
        x=np.hstack([X[k] for k in name])
        model=Ridge(alpha=1,solver='cholesky').fit(x[mask],t[mask],sample_weight=w)
        out[name]=np.clip(model.predict(x),0,[1,1,4])
    return out
pred=regress(train,'B BH BLP BLPH BLPD BG BGLP BGLPH'.split())
cond=regress(train&(t[:,2]>0),['BLP','BLPH'])
bs=np.random.default_rng(20261218).integers(152,size=(10000,152))
def ci(v):return [v.mean(),*np.quantile(v[bs].mean(1),[.025,.975])]
def rho(x,y):return spearmanr(x,y).statistic
def margin(lp):return logsumexp(lp[:,3:]/.7,axis=1)-logsumexp(lp[:,:3]/.7,axis=1)
def mse(a,b):return (a-b)**2
out={}
idx={tag:np.array([x.get('tag')==tag for x in m]) for tag in tags}
for tag,i in idx.items():
    y,s,n=t[i].T
    p=ps[i];g=col('G')[i]
    gap=margin(lp[i])-margin(np.array([x['lp0'] for x in m if x.get('tag')==tag]))
    err={k:mse(v[i],t[i]) for k,v in pred.items()}
    conditional={k:np.maximum(v[i,2],1) for k,v in cond.items()}
    two={k:mse(a*(1-p),n) for k,a in conditional.items()}
    actual=np.array([np.mean([z for z in x['counts'] if z>0] or [0]) for x,v in vs[tag]])
    take=actual>0
    a=pred['BLPH'][i,2]
    res=dict(truth=[y.mean(),s.mean(),n.mean()],predN=a.mean(),mse={k:e.mean(0).tolist() for k,e in err.items()},
        gain=ci(err['BLPH'][:,2]-err['BLP'][:,2]),two_mse={k:v.mean() for k,v in two.items()},two_gain=ci(two['BLPH']-two['BLP']),
        continued=int(take.sum()),cond_mse={k:mse(v[take],actual[take]).mean() for k,v in conditional.items()},
        stop_pred=p.mean(),stop_mse=mse(p,s).mean(),sat=np.mean((p>=.99)|(p<=.01)),min_mass=col('mass')[i].min(),
        entropy=(-xlogy(p,p)-xlogy(1-p,1-p)).mean(),delta_median=np.median(gap),
        rho_stop=[rho(p,s),rho(p,y)],rho_delta=[rho(gap,s),rho(gap,y)],rho_gold_Y=rho(g,y),
        N_bias=ci(a-n),rhoN=rho(a,n))
    for oldtag in ['SFT','SG16']:
        j=idx[oldtag]
        b=pred['BLPH'][j,2]
        res[oldtag]=dict(dN=ci(n-t[j,2]),dHat=ci(a-b),staleMSE=mse(b,n).mean(),refresh=ci(mse(a,n)-mse(b,n)),stop_refresh=ci(mse(p,s)-mse(ps[j],s)))
    out[tag]=res
    print(tag,'truth',np.round(res['truth'],4),'predN',round(a.mean(),4),'bias',np.round(res['N_bias'],4))
    print('N', {k:round(e.mean(0)[2],4) for k,e in err.items()},np.round(res['gain'],4))
    print('Y', {k:round(e.mean(0)[0],4) for k,e in err.items()})
    print('two',res['two_mse'],'cond',res['continued'],res['cond_mse'])
    print('vs SFT', {k:np.round(v,4) for k,v in res['SFT'].items()})
    print('stop',np.round([res[k] for k in ['stop_pred','stop_mse','sat','min_mass','entropy','delta_median']],5),np.round([res['rho_stop'],res['rho_delta']],3))
Path('analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
# Post-hoc: hold the conditional cost head's inputs fixed and only refresh the behavior probability.
control={}
for tag in tags:
    i,j=idx[tag],idx['SFT']
    v=cond['BLPH'][:,2].clip(1,4)
    n=t[i,2]
    est={'old':(1-ps[j])*v[j],'gate':(1-ps[i])*v[j],'both':(1-ps[i])*v[i]}
    e={k:mse(a,n) for k,a in est.items()}
    control[tag]={'means':[u.mean() for u in est.values()],'mse':[u.mean() for u in e.values()],'gate-old':ci(e['gate']-e['old']),'both-gate':ci(e['both']-e['gate'])}
    print('swap',tag,{k:np.round(v,4).tolist() for k,v in control[tag].items()})
Path('swap.json').write_text(json.dumps(control,indent=2,allow_nan=False)+'\n')
