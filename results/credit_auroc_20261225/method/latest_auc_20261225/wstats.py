"""Archived B16 / text / SEU diagnostic only. No model calls."""
from pathlib import Path
from collections import Counter
import json,hashlib,ast
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
O=Path(__file__).resolve().parent
D=O.parents[1]/'ideaspark_run/condition-continue-credit'
G=D/'gold_condition_20261212'
V=D/'gold_visual_20261212'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lookup={}
refs={(r.uid,r.rep,r.k):dict(Y=r.y,before=r.before,after=r.after,drop=False)for r in pd.read_csv('F4.csv').itertuples()}
for f in Path('records/rows').glob('*.json'):
 q=read(f);q['idx']={(r['rep'],r['k']):r for r in q['records']};lookup[q['uid']]=q
meta={(r['u'],r['i'],r['k']):r for r in read(V/'events.json')}
def events():
 for f in Path('records/vis').glob('*.json'):
    blob=read(f);u=blob['job']['uid']
    for z in blob['rows']:
        i,k=z['i'],z['k']
        x={**meta[u,i,k],**z};q=lookup.get(u)
        if x['panel']=='train':
            a=q['idx'][i,k-1]
            x.update(pre=a,caption=a['insert'])
            e=refs[u,i,k];x['d']=e['after']-e['before']
        yield x
def prob(r,j):
    v=np.asarray(r['opt'],float)
    p=np.exp(v-v.max())
    return p[j]/sum(p)
def winner(r,j):
    v=np.asarray(r['opt'],float)
    return -1 if sum(v==v.max())!=1 else int(v.argmax()==j)
def scores(v):
    a,b,c,d,e=v
    return dict(pre=a,mid=b,post=e,round=e-a,text=b-a,resid=e-b,detail=e-d,visual=e-c,old=d-a,low_start=-a)
tr=[]; k8=[]
names=list(scores([0]*5))
N=5000
res=[];paired=[]
def calc(key,d,label,fields=names+['higher'],baseline='round',within=False,match=None):
    d=d.reset_index(drop=True)
    y=d[label].to_numpy(int)
    fi,idx=np.unique(d.family,return_inverse=True)
    n=len(fi)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    assert len(pos)*len(neg)>0 and len(pos)+len(neg)==len(d)
    pp=idx[pos,None]*n+idx[None,neg]
    def matrix(w=None):
        return np.bincount(pp.ravel(),weights=None if w is None else w.ravel(),minlength=n*n).reshape(n,n)
    keep=np.ones(pp.shape,bool) if match is None else (d[match].to_numpy()[pos,None]==d[match].to_numpy()[None,neg])
    denom=matrix(keep)
    mats=[]
    for name in fields:
        x=d[name].to_numpy(float)
        assert np.isfinite(x).all()
        m=matrix(keep*(1+np.sign(x[pos,None]-x[None,neg]))/2)
        strata=[np.arange(len(y))] if match is None else list(d.groupby(match).indices.values())
        check=sum(roc_auc_score(y[t],x[t])*int(y[t].sum())*int(len(t)-y[t].sum()) for t in strata if 0<y[t].sum()<len(t))
        assert abs(check-m.sum())<1e-8
        mats.append(m)
    # draw common families for all predictors and differences
    mats=np.stack(mats,-1)
    rng=np.random.default_rng(20261221)
    meta=dict(rows=len(y),pos=len(pos),neg=len(neg),families=n,groups=int(np.count_nonzero(denom.diagonal())),
              source_max=d.src.value_counts(normalize=True).max())
    def save(tag,point,boot,pairs,units):
        ok=np.isfinite(boot).all(axis=1);boot=boot[ok]
        ref=fields.index(baseline)
        for j,name in enumerate(fields):
            def ci(a):return tuple(np.quantile(a,[.025,.975]))
            lo,hi=ci(boot[:,j]);dl,dh=ci(boot[:,j]-boot[:,ref])
            res.append(dict(sample=key,target=label,method=tag,score=name,auc=point[j],lo=lo,hi=hi,
                ref=baseline,diff=point[j]-point[ref],diff_lo=dl,diff_hi=dh,pairs=int(pairs),units=units,
                valid_draws=len(boot),**meta))
        for first,second in [('post','mid'),('mid','pre'),('post','pre'),('resid','detail'),('resid','visual')]:
            if first not in fields or second not in fields:continue
            j=fields.index(first); l=fields.index(second);lo,hi=ci(boot[:,j]-boot[:,l])
            paired.append(dict(sample=key,target=label,method=tag,a=first,b=second,diff=point[j]-point[l],lo=lo,hi=hi))
    # Form AUROC from pooled event pairs after resampling whole families
    mult=rng.multinomial(n,np.ones(n)/n,size=N).astype(float)
    def agg(m):
        return np.sum((mult@m)*mult,axis=1)
    den=agg(denom)
    with np.errstate(invalid='ignore'):
        boot=np.stack([agg(m)/den for m in np.moveaxis(mats,-1,0)],axis=1)
    save('pooled' if match is None else 'matched_'+match,mats.sum(axis=(0,1))/denom.sum(),boot,denom.sum(),n)
    if within:
        j=np.flatnonzero(denom.diagonal())
        cells=mats[j,j]/denom[j,j,None]
        m=len(j)
        rng=np.random.default_rng(20261221)
        b=rng.multinomial(m,np.ones(m)/m,size=N)@cells/m
        save('same_prefix',cells.mean(axis=0),b,denom[j,j].sum(),m)
# Same views with original or neutral text, then reference view with text held neutral.
h=pd.read_csv(O/'words_scores.csv')
h['family']=h.sha;h['src']=h.bench
assert len(h)==96 and h.family.nunique()==32 and h.groupby('family').size().eq(3).all()
for name in ['raw','neutral','supplement']:
    h['success']=h[name].gt(0)
    calc('words_'+name,h,'success',['G_raw','G_neutral','G_supplement'],'G_'+name)
for name,start,end in [('caption','raw','neutral'),('detail','neutral','supplement')]:
    h['gain']=h[end].gt(h[start])
    h['d']=h['G_'+end]-h['G_'+start]
    assert np.allclose(h.d,h['D_'+name])
    calc('words_'+name,h,'gain',['d','G_'+end,'G_'+start],'G_'+end)
pd.DataFrame(res).to_csv(O/'words_auc.csv',index=False)
