"""Secondary check for within-question discrimination and the direct gate on existing rollouts."""
from analyze import np,json,step,uid,val,targets,lp,fam,pred,pstop,Path
from scipy.stats import spearmanr
from collections import Counter
rng=np.random.default_rng(181218)
mask=step==17
print('--- Direct gate in train-source holdout ---')
names=np.array(['locate','re_examine','fallback','commit','abstain'])
words=np.array([x.get('word','') for x in __import__('analyze').m])
print('actual words',Counter(words[mask]))
print('five first-token argmax observed',np.mean(names[np.argmax(lp[mask],axis=1)]==words[mask]))
print('decision vs execution mismatch',np.sum(np.isin(words[mask],['commit','abstain'])!=targets[mask,1]))
for a in (17,0):
    z=step==a
    print('step',a,'raw mean Pstop, Y, S, N by bins')
    for lo,hi in [(0,.01),(.01,.5),(.5,.99),(.99,1.001)]:
        g=z&(pstop>=lo)&(pstop<hi)
        if sum(g):print(lo,'n',sum(g),np.round(np.r_[np.mean(pstop[g]),targets[g].mean(0)],4))
    print('by source',[(str(k),sum(z&(val('bench')==k))) for k in np.unique(val('bench')[z])])
print('--- within mixed UID, step17 ---')
groups=[np.where((step==17)&(uid==u))[0] for u in np.unique(uid[mask])]
mixed=[ix for ix in groups if np.ptp(targets[ix,0])>0]
print('n uids',len(groups),'n mixed',len(mixed),'paths',sum(map(len,mixed)))
def ci(a):
    a=np.array(a)
    return np.round([a.mean(),*np.quantile(a[rng.integers(len(a),size=(10000,len(a)))].mean(1),[.025,.975])],4)
def rank(ix,v):
    y=targets[ix,0]
    gaps=v[ix][y==1][:,None]-v[ix][y==0][None,:]
    return ((gaps>0)+.5*(gaps==0)).mean()
for k,v in [('pstop',pstop),('G',val('G'))]+[(k,a[:,0]) for k,a in pred.items()]:
    print(k,ci([rank(ix,v) for ix in mixed]))
print('--- K8 quantile descriptive ---')
for k,v in [('pstop',pstop),('G',val('G')),('BH',pred['BH'][:,0]),('BGLH',pred['BGLH'][:,0])]:
    idx=np.flatnonzero(step==0)
    gs=np.array_split(idx[np.argsort(v[idx])],4)
    print(k,'mean Y by quartile',[round(float(targets[g,0].mean()),4) for g in gs])
print('--- Controls ---')
print('K8 mean absolute errors S',np.mean(abs(pstop[step==0]-targets[step==0,1])))
print('number of test families with canonical overlap',len(set(fam[mask]))-len(groups))
print('step17 raw gated saturated',np.mean(np.maximum(pstop[mask],1-pstop[mask])>=.99))
print('--- Prediction vs independent siblings (step17 only) ---')
g8=json.loads(Path('source_g8.json').read_text())
sel=[r for r in __import__('analyze').m if r['step']==17]
assert all(g8[r['uid']][r['i']]==r['Y'] for r in sel)
loo=np.array([(sum(g8[r['uid']])-r['Y'])/7 for r in sel])
def fam_avg(x):
    f=fam[mask]
    return np.array([x[f==k].mean() for k in np.unique(f)])
loo_err=fam_avg((loo-targets[mask,0])**2)
print('other 7 mean squared error',loo_err.mean())
for k,v in pred.items():
    e=fam_avg((v[mask,0]-targets[mask,0])**2)
    print(k,'error delta vs sibling',ci(e-loo_err))
