"""Cluster on primary source image bytes. Macro uses the set of estimable benches."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from functools import lru_cache
rng=np.random.default_rng(20261225)
B=2000
tables=[]
def conf(v):
 a=v[np.isfinite(v)]
 return dict(valid=len(a),lo=np.quantile(a,.025),hi=np.quantile(a,.975)) if len(a)>100 else dict(valid=len(a))
def ratio(pos,den):
 return np.divide(pos,den,out=np.full(np.shape(pos),np.nan),where=den!=0)
def draw(d):
 # Fixed number of draws per benchmark. Each family sampled once per draw
 # even if there are several near-duplicate questions on the image.
 return {b:(list(sorted(set(v.fam))),rng.multinomial(v.fam.nunique(),np.ones(v.fam.nunique())/v.fam.nunique(),size=B).astype(float)) for b,v in d.groupby('bench')}
def family_auc(d,code,boot,base):
 # O(B*rows) weighted rank statistic, ties receive half weight.
 v=d[code].to_numpy()
 y=d.target.to_numpy().astype(bool)
 if not 0<y.sum()<len(y):return np.nan,np.full(B,np.nan)
 s=np.argsort(v,kind='stable')
 ix=np.r_[0,np.flatnonzero(np.diff(v[s]))+1]
 ys=y[s]
 point=((rankdata(v)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))
 if not boot:return point,None
 fam,ws=base
 ids=pd.Index(fam).get_indexer(d.fam)[s]
 assert (ids>=0).all()
 def block(w):
    z=w[:,ids]
    p=np.add.reduceat(z*ys,ix,axis=1)
    n=np.add.reduceat(z*~ys,ix,axis=1)
    return ratio((p*(n.cumsum(1)-.5*n)).sum(1),p.sum(1)*n.sum(1))
 return point,np.concatenate([block(w) for w in np.array_split(ws,4)])
def same(d,c):
 vals=[]
 for _,g in d.groupby('i'):
    y=g.target.to_numpy().astype(bool);v=g[c].to_numpy()
    if y.any() and not y.all():
        vals.append((rankdata(v)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))
 return len(vals),np.mean(vals) if vals else np.nan
def run(data,label,codes,scope,base,ci=(),match=(),reference=None):
 d=data.dropna(subset=[label]).copy()
 d['target']=d[label].astype(int)
 assert set(d.target)<={0,1}
 if reference:
    # same support, same bootstrap weights for paired comparisons
    d=d.dropna(subset=[reference]).copy()
 for code in codes:
    a=d[np.isfinite(d[code])]
    out=[];bs=[];ds=[]
    for b,x in a.groupby('bench'):
        boot=code in ci
        row=dict(scope=scope,target=label,score=code,bench=b,n=len(x),pos=x.target.sum(),fam=x.fam.nunique(),questions=x.i.nunique())
        if code in match:row['paired_q'],row['within_q']=same(x,code)
        row['auc'],reps=family_auc(x,code,boot,base[b])
        if boot and np.isfinite(row['auc']):
            bs.append(reps);row.update(conf(reps))
            if reference:
                ref,rb=family_auc(x,reference,True,base[b]);ds.append(reps-rb)
                row.update(reference=reference,delta=row['auc']-ref,**{'d'+k:v for k,v in conf(ds[-1]).items()})
        out.append(row)
    if not out:continue
    z=pd.DataFrame(out)
    r=dict(scope=scope,target=label,score=code,bench='MACRO',n=len(a),pos=a.target.sum(),fam=a.fam.nunique(),questions=a.i.nunique(),auc=z.auc.mean(),benches=z.auc.notna().sum())
    if code in match:r.update(paired_q=z.paired_q.sum(),within_q=z.within_q.mean(),paired_b=z.within_q.notna().sum())
    if bs:r.update(conf(np.mean(bs,0)))
    if ds:r.update(reference=reference,delta=z.delta.mean(),**{'d'+k:v for k,v in conf(np.mean(ds,0)).items()})
    out.append(r)
    tables.extend(out)
def save(f):
 d=pd.DataFrame(tables)
 assert not d.duplicated(['scope','target','score','bench']).any()
 d.to_csv(f,index=False)
 print(f,len(d),d.auc.count())
 tables.clear()
