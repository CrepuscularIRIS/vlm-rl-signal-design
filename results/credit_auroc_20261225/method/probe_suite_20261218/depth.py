"""Temporal holdout. Use only historical mixed training groups with complete old scores."""
import pandas as pd,numpy as np,json
from train import fit,score,wt
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from suite import here,ci
def boot(v):
    rng=np.random.default_rng(20261218)
    return ci(v.mean(),np.concatenate([v[rng.integers(len(v),size=(200,len(v)))].mean(1) for _ in range(50)]))
def run(arm,split):
    path=here.parents[1]/'ideaspark_run/condition-continue-credit/gold_peak_conversion_20261217'
    df=pd.read_csv(path/(arm+'.csv.gz'))
    assert df.m.between(1,7).all() and not df.duplicated(['step','i','q']).any()
    seen=set(df.sha[df.step<=split])
    out={}
    for dep in range(1,5):
        a=df.loc[df.N>dep].copy()
        a=a[(a.step<=split)|~a.sha.isin(seen)].reset_index(drop=True)
        tr=(a.step<=split).to_numpy()
        idx=np.flatnonzero(~tr)
        fam=a.sha.to_numpy()
        assert not set(fam[tr])&set(fam[idx])
        y=a.Y.to_numpy()
        hist=a[['root']+['G'+str(j) for j in range(1,dep+1)]].to_numpy()
        assert np.isfinite(hist).all()
        G=hist[:,-1:]
        diffs=np.column_stack([G[:,0]-hist[:,-2],G[:,0]-hist[:,0],G[:,0]-hist[:,:-1].max(1)])
        if dep==1:diffs=diffs[:,:1]
        models={'mean':np.full(len(idx),np.average(y[tr],weights=wt(fam[tr])))}
        for target,blocks in [('G',[G]),('history',[G,diffs])]:
            w=fit([x[tr] for x in blocks],y[tr],fam[tr])
            models[target]=expit(score(w,*[x[idx] for x in blocks]))
        F,inv,cnt=np.unique(fam[idx],return_inverse=True,return_counts=True)
        def ag(z):return np.bincount(inv,weights=z)/cnt
        src=a.src.to_numpy()[idx]
        b=y[idx];w=1/cnt[inv]
        vals={};loss={}
        pairs=[]
        for ii in a.iloc[idx].groupby('q').indices.values():
            assert len(set(fam[idx][ii]))==1
            pairs.extend((i,j) for i in ii if b[i] for j in ii if not b[j])
        u,v=np.asarray(pairs).T
        for k,p in models.items():
            loss[k]=ag((p-b)**2)
            win=(1+np.sign(p[u]-p[v]))/2
            pts=pd.Series(win).groupby(fam[idx][u]).mean().values
            vals[k]=dict(auc=roc_auc_score(b,p,sample_weight=w),loss=loss[k].mean(),within=boot(pts))
        out[dep]=dict(train=int(tr.sum()),rows=len(idx),families=len(F),pair_families=len(pts),
            pairs=len(u),source_weights={k:ag(src==k).mean() for k in sorted(set(src))},truth=ag(b).mean(),
            metrics=vals,diffG=boot(loss['G']-loss['mean']),diffHistory=boot(loss['history']-loss['G']))
        print(arm,dep,len(idx),len(F),len(pts),len(u),np.round([vals['G']['auc'],*vals['G']['within'],*out[dep]['diffG'],*out[dep]['diffHistory']],5))
    return out
if __name__=='__main__':
    d={tag:run(tag,s) for tag,s in [('H',38),('Gold16',12)]}
    (here/'depth.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
