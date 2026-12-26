"""Refit small, fixed-regularization readouts on natural logs only."""
import json, gzip
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.special import softmax,expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import GroupKFold
from future import predict
base=Path(__file__).resolve().parent
bank=base.parent/'state_bank_20261218/bank'
hz=base.parent/'horizon_g8_20261218'
def load():
    a,y=[list(map(json.loads,(bank/(k+'.jsonl')).open())) for k in ('state','labels')]
    z=np.load(bank/'hidden.npz')
    assert z['key'].tolist()==[r['key'] for r in a]==[v['key'] for v in y]
    h=z['H'].astype(float)
    ordered=json.loads((base.parent/'logit_delta_20261218/ordered.json').read_text())
    raw=defaultdict(list)
    path=base.parents[1]/'ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/review16/raw/rollouts.jsonl.gz'
    for tag,t,u,yy,n,end,*_ in map(json.loads,gzip.open(path)):
        if tag=='SG16' and t in (15,16):raw[u].append([n,yy,end])
    assert len(ordered)==len(raw)==512 and all(sorted(ordered[u])==sorted(v) for u,v in raw.items())
    data=[]
    for i,(r,v) in enumerate(zip(a,y)):
        assert r['budget']==4 and r['depth']==1
        if r['split']!='fit':continue
        assert r['step'] in (15,16) and ordered[r['uid']][r['sample']][:2]==[v['N']+1,v['Y']]
        if v['N']>0:data.append((r['uid'],r['sample'],r['family'],v['Y'],v['N'],r['lp'],h[i],i))
    assert len(data)==347
    for rank in range(4):
        with np.load(hz/f'r{rank}.npz') as z:
            for r,v in zip(json.loads(str(z['meta'])),z['h'],strict=True):
                if r['i']<2:continue
                n,w,_=ordered[r['uid']][r['i']]
                assert n==r['counts'][r['i']] and n>1 and r['step'] in (15,16)
                data.append((r['uid'],r['i'],r['family'],w,n-1,r['lp'],v,-1))
    u,s,g,Y,N,lp,H,j=map(np.array,zip(*data))
    assert len(set(zip(u,s)))==len(u)==1290 and set(N)=={1,2,3,4} and set(Y)=={0,1}
    assert not set(g)&{r['family'] for r in a if r['split']!='fit'}
    return a,y,h,g,Y,N,lp,H.astype(float),j
def wt(g):
    counts=Counter(g)
    return np.array([1/counts[f] for f in g])
def fit(blocks,t,g,ridge=False):
    w=wt(g)
    mu=[];sd=[]
    for x in blocks:
        s=StandardScaler().fit(x,sample_weight=w)
        mu.extend(s.mean_)
        sd.extend(s.scale_*np.sqrt(np.average((s.transform(x)**2).sum(1),weights=w)))
    x=(np.column_stack(blocks)-mu)/sd
    model=Ridge(alpha=1.,solver='cholesky') if ridge else LogisticRegression(C=1.,max_iter=500,tol=1e-7)
    model.fit(x,t,sample_weight=w)
    if not ridge and len(model.classes_)>2:assert list(model.classes_)==[1,2,3,4]
    coef=np.atleast_2d(model.coef_)/sd
    return np.column_stack([np.atleast_1d(model.intercept_)-coef@mu,coef]).squeeze()
def behavior(lp,temp):
    return np.column_stack([lp-lp.mean(1,keepdims=True),softmax(lp/temp,axis=1)])
def score(w,*xs):
    return np.column_stack(xs)@w[1:]+w[0]
def train():
    a,y,h,g,Y,N,lp,H,j=load()
    L=behavior(lp,1.)
    avg=lambda t:np.average(t,weights=wt(g))
    d=dict(F=fit([H],Y,g),N=fit([H],N,g),L=fit([L],Y,g),LH=fit([L,H],Y,g),
           horizon=fit([H],N,g,True))
    assert np.allclose(d['horizon'],np.load(hz/'after_first_g8.npy'),atol=1e-9)
    for k,m,t in [('given_long',N>=3,Y),('pos',Y==1,N),('neg',Y==0,N)]:
        d[k]=fit([H[m]],t[m],g[m])
    # No training-row H predictions are passed in-sample to the stack.
    fv=np.full(len(g),np.nan);lv=fv.copy()
    for tr,va in GroupKFold(5).split(H,groups=g):
        assert not set(g[tr])&set(g[va])
        fv[va]=expit(score(fit([H[tr]],Y[tr],g[tr]),H[va]))
        lv[va]=np.clip(score(fit([H[tr]],N[tr],g[tr],True),H[va]),1,4)
    assert np.isfinite(fv+lv).all()
    m=j>=0
    G=np.array([[r['gold'],r['mc']] for r in a],float)
    for name,extras in [('G',[]),('base',[L[m],lv[m,None]]),('stack',[L[m],lv[m,None],fv[m,None]])]:
        d[name]=fit([G[j[m]],*extras],Y[m],g[m])
    np.savez_compressed(base/'heads.npz',**d)
    p=predict(h)
    T=np.array([r['temperature'] for r in a])[:,None]
    B=behavior(np.array([r['lp'] for r in a]),T)
    P=dict(F=p['F'],given_long=p['given_long'],horizon=p['horizon'],rawG=G[:,0],
           mean=np.full(len(a),avg(Y)),long_mean=np.full(len(a),np.average(Y[N>=3],weights=wt(g[N>=3]))))
    for name,x in [('G',[G]),('base',[G,B,p['horizon']]),('stack',[G,B,p['horizon'],p['F']]),('L',[B]),('LH',[B,h])]:
        P[name]=expit(score(d[name],*x))
    stats={}
    for name,m in [('all',N>0),('long',N>=3),('hasGold',j>=0)]:
        stats[name]=dict(rows=int(m.sum()),families=len(set(g[m])),success=int(Y[m].sum()),
                         rate=np.average(Y[m],weights=wt(g[m])),lengths=sorted(Counter(map(int,N[m])).items()))
    aux={}
    for k in range(1,5):
        aux[f'by{k}']=(p['by_k'][:,k-1],np.ones(len(a)) if k==4 else p['length_only'][:,:k].sum(1),avg((N<=k)&(Y==1)),avg(Y))
    tail=p['length_only'][:,2:].sum(1)
    aux.update(long=(tail,tail,avg(N>=3),1.),long_success=(p['long_success'],tail,avg((N>=3)&(Y==1)),avg(Y)),
               long_failure=(p['long_failure'],tail,avg((N>=3)&(Y==0)),1-avg(Y)))
    return a,y,P,aux,stats
if __name__=='__main__':print(train()[-1])
