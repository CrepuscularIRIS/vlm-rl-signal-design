"""Diagnostic ridge readout fitted only on source training histories. Never fit on K8."""
import numpy as np,json
from scipy.special import softmax
from scipy.stats import spearmanr
from collections import Counter
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import hashlib
m=[];h=[];drops=Counter()
for i in range(4):
    f=np.load(f'r{i}.npz')
    m.extend(json.loads(str(f['meta']))); h.append(f['h']); drops.update(json.loads(str(f['drops'])))
    print('rank',i,'n',len(f['h']),'peak GiB',round(float(f['peak'])/2**30,2),'read sec',round(float(f['seconds']),1))
h=np.concatenate(h).astype(float)
def val(k):return np.array([x[k] for x in m])
def families(ix):return len(np.unique(fam[ix]))
def weights(ix):
    c=Counter(fam[ix])
    return np.array([1/c[x] for x in fam[ix]])
step=val('step');fam=val('family');uid=val('uid')
assert len(h)==len(m) and len(set((x['step'],x['uid'],x['i']) for x in m))==len(m)
train=np.isin(step,[15,16])
alltests=set(fam[~train])
print('drops',drops,'train overlaps removed',sum(train & np.isin(fam,list(alltests))))
train &= ~np.isin(fam,list(alltests))
print('test-test overlap',len(set(fam[step==17])&set(fam[step==0])))
assert sum(step==0)==families(step==0)==152
print('controls',len([x for x in m if 'control' in x]),np.array([x['control'] for x in m if 'control' in x])[:,[0,2]].max(0),min(x['control'][1] for x in m if 'control' in x))
print('h shape',h.shape,'mass quantile',np.quantile(val('mass'),[0,.01,.5,1]))
print('population, n, unique queries, families, Y, S, N')
targets=np.stack([val(k) for k in ('Y','S','N')],1)
for a in [15,16,17,0]:
    mask=step==a
    print(a,sum(mask),len(set(uid[mask])),families(mask),targets[mask].mean(0))
lp=val('lp')
feat={'B':np.column_stack([val('mc'),val('length'),val('vis')]),
      'L':lp-lp.mean(1,keepdims=True),'D':h[:,0],'H':h[:,1],'G':val('G')[:,None]}
X={}
sw=weights(train)
for key,v in feat.items():
    x=StandardScaler().fit(v[train],sample_weight=sw).transform(v)
    X[key]=x/np.sqrt(np.average((x[train]**2).sum(1),weights=sw))
modelnames=['B','BL','BD','BH','BLH','BG','BGL','BGH','BGLH']
pred={}
for name in modelnames:
    x=np.hstack([X[k] for k in name])
    model=Ridge(alpha=1,solver='cholesky').fit(x[train],targets[train],sample_weight=sw)
    pred[name]=np.clip(model.predict(x),0,[1,1,4])
pstop=softmax(lp/np.where(step[:,None]==0,.7,1),axis=1)[:,3:].sum(1)
out={}
for code in (17,0):
    ix=step==code; f=fam[ix]; y=targets[ix]
    families_unique,idx=np.unique(f,return_inverse=True); n=len(families_unique)
    def means(a):
        return np.stack([a[idx==j].mean(0) for j in range(n)])
    basep=means(y)
    rng=np.random.default_rng(20261218)
    bs=rng.integers(n,size=(10000,n))
    err={k:means((v[ix]-y)**2) for k,v in pred.items()}
    print('split',code,'family means',basep.mean(0))
    print('model Y,S,N MSE')
    for k in err:print(k,np.round(err[k].mean(0),5))
    dif={}
    for a,b in [('BL','B'),('BH','B'),('BH','BL'),('BLH','BL'),('BG','B'),('BGL','BG'),('BGLH','BGL'),('BGLH','BG'),('BH','BD')]:
        diff=err[a]-err[b];ci=np.quantile(diff[bs].mean(1),[.025,.975],axis=0)
        dif[a+'-'+b]=np.vstack([diff.mean(0),ci]).T.tolist()
        print(a+'-'+b,np.round(np.array(dif[a+'-'+b]),4).tolist())
    print('direct gate stop pred, obs, mse, rho',means(pstop[ix]).mean(),basep.mean(0)[1],means((pstop[ix]-y[:,1])**2).mean(),spearmanr(pstop[ix],y[:,1]).statistic)
    if code==17:
        print('gate AUC',roc_auc_score(y[:,1],pstop[ix],sample_weight=weights(ix)))
    print('rho vs Y,N,S',[(k,round(spearmanr(a[ix],y[:,0]).statistic,3),round(spearmanr(a[ix],y[:,2]).statistic,3),round(spearmanr(a[ix],y[:,1]).statistic,3)) for k,a in [('pstop',pstop),('gold',val('G')),('H->Y',pred['BH'][:,0])]])
    for subgroup in [1,0]:
        sub=val('mc')[ix]==subgroup
        print('mc',subgroup,len(set(f[sub])), {k:round(float(np.average((pred[k][ix][sub,0]-y[sub,0])**2,weights=weights(ix & (val('mc')==subgroup)))),4) for k in modelnames})
    out[code]=dict(families=n,errors={k:v.mean(0).tolist() for k,v in err.items()},diffs=dif)
Path('analysis.json').write_text(json.dumps(out,indent=2))
