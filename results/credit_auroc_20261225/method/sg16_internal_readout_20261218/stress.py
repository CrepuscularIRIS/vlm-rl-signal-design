"""After-the-fact diagnostic. Fixed source calibration, no K8 tuning."""
from analyze import *
# Contrast raw logits with probability input under the same sampling temperature as each validation source.
s=softmax(lp/np.where(step[:,None]==0,.7,1),axis=1)
for k,v in [('P',s),('C',pstop[:,None])]:
    x=StandardScaler().fit(v[train],sample_weight=sw).transform(v)
    X[k]=x/np.sqrt(np.average((x[train]**2).sum(1),weights=sw))
for name in ['BC','BP','BLP','BLPH','BGC','BGP','BGLP','BGLPH']:
    x=np.hstack([X[k] for k in name])
    model=Ridge(alpha=1,solver='cholesky').fit(x[train],targets[train],sample_weight=sw)
    pred[name]=np.clip(model.predict(x),0,[1,1,4])
print('--- SECONDARY ---')
for z in (17,0):
    mask=step==z;f=fam[mask]; y=targets[mask]
    def groupmean(x):
        return np.array([x[f==a].mean(axis=0) for a in np.unique(f)])
    def ci(d):
        rand=np.random.default_rng(181218)
        return np.round([d.mean(), *np.quantile(d[rand.integers(len(d),size=(10000,len(d)))].mean(1),[.025,.975])],5)
    e={k:groupmean((v[mask]-y)**2) for k,v in pred.items()}
    print(z,'n',len(f))
    for k in ['BC','BP','BLP','BLPH','BGC','BGP','BGLP','BGLPH']:
        print(k,e[k].mean(0).round(5))
    for k,b,t in [('BLPH','BLP',2),('BH','BP',2),('BGLP','BG',0),('BGC','BG',0),('BGL','BGC',0)]:
        print(k,b,t,ci(e[k][:,t]-e[b][:,t]))
    if z==17:
        u=uid[mask]
        ratio=[]
        for key in sorted(set(u)):
            ix=np.flatnonzero(u==key)
            if np.ptp(y[ix,0])==0:continue
            a={}
            for k in ('BG','BGL','BGC','BGP','BGLP'):
                v=pred[k][mask][ix,0]
                diff=v[y[ix,0]==1][:,None]-v[y[ix,0]==0][None,:]
                a[k]=np.mean((diff>0)+.5*(diff==0))
            ratio.append(a)
        for k in ratio[0]:
            print('same-question',k,'mean',np.mean([a[k] for a in ratio]),'paired gain vs BG',ci(np.array([a[k]-a['BG'] for a in ratio])))
        ix=pstop[mask]>=.99
        print('almost sure stop',sum(ix),'stopped',sum(y[ix,1]),'correct',sum(y[ix,0]),'answered incorrect',sum(y[ix,1]*(1-y[ix,0])))
        for lo,hi in [(0,.25),(.25,.75),(.75,1.001)]:
            a=ix&(val('G')[mask]>=lo)&(val('G')[mask]<hi)
            print('G',lo,'high stop',sum(a),len(set(f[a])),y[a].mean(0))
