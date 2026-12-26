import numpy as np,pandas as pd, json,hashlib
from pathlib import Path
from sklearn.metrics import roc_auc_score
O=Path(__file__).resolve().parent
E=O.parents[1]/'ideaspark_run/condition-continue-credit/behavior_testbed/next_action_20261222/expand152'
N=5000
def score(g0,g1,g2,mc=True):
    d=g2-g1;t=.06209738914294238 if mc else .01
    def l(x):
        x=np.clip(x,1e-12,1-1e-12);return np.log(x/(1-x)) if mc else np.log(x)
    return dict(gate=int(abs(g1-g0)<=t and g2>max(g0,g1)+t),signed=d,positive=max(0,d),surplus=max(0,g2-max(g0,g1)),odds=l(g2)-l(g1),gate_amp=d*int(abs(g1-g0)<=t and g2>max(g0,g1)+t),oddspos=max(0,l(g2)-l(g1)),net=g2-g0,soft=max(0,d-abs(g1-g0)),level=g2)
names=list(score(.1,.3,.6))
def stats(x,tag,label,methods,ref='gate',mode='all',wt=None):
    x=x.copy().reset_index(drop=True)
    y=x[label].astype(bool).to_numpy(); a,b=np.where(y)[0],np.where(~y)[0]
    if min(len(a),len(b))==0:return []
    idx,keys=pd.factorize(x.fam);n=len(keys)
    rng=np.random.default_rng(20261224)
    w=np.vstack([np.ones(n),rng.multinomial(n,[1/n]*n,size=N)])
    L,H=np.repeat(a,len(b)),np.tile(b,len(a))
    if mode!='all':
        k=x[mode].to_numpy();mask=k[L]==k[H];L=L[mask];H=H[mask]
    if not len(L):return []
    bins=idx[L]*n+idx[H]
    def boot(v):
        matrix=np.bincount(bins,weights=v,minlength=n*n).reshape(n,n)
        if mode in ("path","fam"):
            assert (idx[L]==idx[H]).all()
            return w@np.diag(matrix)
        return ((w@matrix)*w).sum(1)
    den=boot(np.ones(len(L)));den[den==0]=np.nan
    out={}; ties={}
    for m in methods:
        v=x[m].to_numpy(float);assert np.isfinite(v).all()
        gap=v[L]-v[H]
        out[m]=boot((gap>0)+.5*(gap==0))/den;ties[m]=np.mean(gap==0)
        if mode=='all': assert abs(roc_auc_score(y,v)-out[m][0])<1e-9
    ci=lambda v:np.nanquantile(v[1:],[.025,.975])
    ans=[]
    for m,v in out.items():
        lo,hi=ci(v);d=v-out[ref];dl,dh=ci(d)
        ans.append(dict(panel=tag,target=label,match=mode,signal=m,n=len(x),pos=len(a),families=n,positive_fam=len(set(idx[L])),pairs=len(L),ties=ties[m],auc=v[0],lo=lo,hi=hi,ref=ref,diff=d[0],dlo=dl,dhi=dh,valid=np.isfinite(v[1:]).sum()))
    return ans
def supply(x,tag,label,methods,gate='gate'):
    k=int(x[gate].sum());o=[]
    if not k:return o
    for m in methods:
        v=x[m].to_numpy();th=np.sort(v)[-k]
        w=(v>th).astype(float);w+=(v==th)*(k-w.sum())/sum(v==th)
        assert abs(w.sum()-k)<1e-6
        z=x[label].to_numpy();o.append(dict(panel=tag,target=label,signal=m,n=len(x),k=k,threshold=th,positive_available=sum(v>0),hits=w@z,precision=w@z/k,base=z.mean()))
    return o
def deep():
    d=pd.read_csv(O.parent/'delay_credit_auc_20261222/f4_scores.csv',float_precision='round_trip').sort_values(['uid','rep','k'])
    d['second']=d.groupby(['uid','rep']).post.shift(-1);d=d[d.second.notna()].copy()
    x=pd.DataFrame([score(z.pre,z.post,z.second,z.mc) for z in d.itertuples()])
    for k in ['uid','rep','sha','k','bench','mc','y','later','end','late_only']:
        x[k]=d[k].values
    assert np.all(x.gate==d.gate.to_numpy()) and len(x)==648
    x['fam']=x.sha;x['source']=x.bench;x['path']=x.uid+'_'+x.rep.astype(str)
    x.to_csv(O/'deep.csv',index=False)
    a=[];b=[]
    for tag,s in [('success_mc',x.query('mc==1 and y==1')),('mc',x.query('mc==1')),('short',x.query('mc==0'))]:
        for y in ['later','end','late_only']:
            a+=stats(s,tag,y,names)
            a+=stats(s,tag,y,names,mode='path')
            b+=supply(s,tag,y,names)
    pd.DataFrame(a).to_csv(O/'deep_auc.csv',index=False)
    pd.DataFrame(b).to_csv(O/'deep_supply.csv',index=False)
if __name__=='__main__':deep()
