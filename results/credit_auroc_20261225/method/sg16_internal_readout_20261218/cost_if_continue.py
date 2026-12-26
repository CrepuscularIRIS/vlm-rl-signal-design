"""Exploratory follow-up: condition on an actual second delivered crop. No change to environments."""
from analyze import *
print('---- CONDITIONAL ----')
eligible=train&(targets[:,2]>0)
gs=json.loads(Path('../../ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/recovery16/k8_compact16.json').read_text())
sn=targets[:,2].copy()
for i in np.where(step==0)[0]:
    vals=[x[1] for x in gs[uid[i]]['SG16'] if x[1]>0]
    sn[i]=np.mean(vals) if vals else 0
feat['P']=softmax(lp/np.where(step[:,None]==0,.7,1),axis=1)
sw=weights(eligible)
for key,v in feat.items():
    x=StandardScaler().fit(v[eligible],sample_weight=sw).transform(v)
    X[key]=x/np.sqrt(np.average((x[eligible]**2).sum(1),weights=sw))
print('train with second',sum(eligible),families(eligible))
for code in (17,0):
    ix=(step==code)&(sn>0)
    f=fam[ix]
    err={}
    for name in ['B','BLP','BH','BLPH']:
        x=np.hstack([X[k] for k in name])
        reg=Ridge(alpha=1,solver='cholesky').fit(x[eligible],sn[eligible],sample_weight=sw)
        v=np.clip(reg.predict(x[ix]),1,4)
        e=(v-sn[ix])**2
        err[name]=np.array([e[f==fa].mean() for fa in np.unique(f)])
    print(code,sum(ix),families(ix),{k:round(v.mean(),5) for k,v in err.items()})
    d=err['BLPH']-err['BLP']
    print('delta',d.mean(),np.quantile(d[np.random.default_rng(20261218).integers(len(d),size=(10000,len(d)))].mean(1),[.025,.975]))
# Diagnostic two-part estimate on ALL validation states. No observed action is passed as input.
for code in (17,0):
    ix=step==code
    f=fam[ix]
    for name in ('BLP','BLPH'):
        x=np.hstack([X[k] for k in name])
        reg=Ridge(alpha=1,solver='cholesky').fit(x[eligible],sn[eligible],sample_weight=sw)
        v=np.clip(reg.predict(x[ix]),1,4)*(1-pstop[ix])
        print('two-part',code,name,'N mse',np.average((v-targets[ix,2])**2,weights=weights(ix)))
