"""Additional descriptive controls on the held-out SG16 natural traces, no K8 fitting."""
import json,numpy as np
from collections import Counter
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
m=[];h=[]
for i in range(4):
    a=np.load(f'../sg16_internal_readout_20261218/r{i}.npz')
    m+=json.loads(str(a['meta'])); h.extend(a['h'])
def col(k):return np.array([r[k] for r in m])
h=np.array(h,float)
lp=col('lp')
P=softmax(lp,axis=1)
tr=np.isin(col('step'),[15,16])
te=col('step')==17
fam=col('family')
assert not set(fam[tr])&set(fam[te])
def w(i):
    c=Counter(fam[i])
    return np.array([1/c[k] for k in fam[i]])
sw=w(tr);tw=w(te)
data={'B':np.column_stack([col('mc'),col('length'),col('vis')]),'L':lp-lp.mean(1,keepdims=True),'P':P,'H':h[:,1],'D':h[:,0]}
X={}
for k,v in data.items():
    x=StandardScaler().fit(v[tr],sample_weight=sw).transform(v)
    X[k]=x/np.sqrt(np.average((x[tr]**2).sum(1),weights=sw))
t=np.stack([col('G'),col('N')==4,col('N')>=2,col('N'),col('Y')],1)
u=np.unique(fam[te]);bs=np.random.default_rng(20261218).integers(len(u),size=(10000,len(u)))
def group(x):return np.stack([x[fam[te]==f].mean(0) for f in u])
def ci(x):return np.round(np.vstack([x.mean(0),np.quantile(x[bs].mean(1),[.025,.975],axis=0)]).T,5)
print('G, N=4, N>=2, N, Y',tr.sum(),te.sum(),len(u),t[te].sum(0))
err={};pred={}
for k in ['B','BLP','BH','BLPD','BLPH']:
    x=np.hstack([X[a] for a in k])
    model=Ridge(alpha=1,solver='cholesky').fit(x[tr],t[tr],sample_weight=sw)
    v=np.clip(model.predict(x[te]),0,[1,1,1,4,1])
    err[k]=group((v-t[te])**2)
    pred[k]=v
    print(k,'MSE',err[k].mean(0).round(5),'AUC N4,N>=2',np.round([roc_auc_score(t[te,i],v[:,i],sample_weight=tw) for i in [1,2]],4),'Gold rho',round(spearmanr(t[te,0],v[:,0]).statistic,4))
print('delta BLPH-BLP',ci(err['BLPH']-err['BLP']))
print('delta BLPH-BLPD',ci(err['BLPH']-err['BLPD']))
for k in [0,1]:
    ix=col('mc')[te]==k
    print('mc',k,ix.sum(),'Gold true mean, predictions MAE, rho',np.round([t[te][ix,0].mean(),np.abs(pred['BLPH'][ix,0]-t[te][ix,0]).mean(),spearmanr(pred['BLPH'][ix,0],t[te][ix,0]).statistic],4))
# Decompose unadjusted MSE into mean error per question and residual error within the same question.
def decomposition(k):
    e=pred[k]-t[te]
    means=group(e)
    within=group(e**2)-means**2
    assert np.allclose(within+means**2,err[k])
    return within,means**2
a,b=decomposition('BLPH')
c,d=decomposition('BLP')
print('within Y/N raw errors', np.round([c[:,[4,3]].mean(0),a[:,[4,3]].mean(0)],5))
print('N within / mean improvement',ci(np.column_stack([(a-c)[:,3],(b-d)[:,3]])))
