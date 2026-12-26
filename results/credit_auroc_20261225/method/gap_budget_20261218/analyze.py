"""Only CPU readouts on archived rollouts. Conditional on a delivered next crop."""
from pathlib import Path
import json
from collections import Counter
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from train import fit,score,wt,expit
from data import load
here=Path(__file__).resolve().parent
old=here.parent/'commit_attention_20261218'
def save(name,x):(here/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
class Groups:
    def __init__(self,d):
        self.d=d
        f,i,c=np.unique(d.family,return_inverse=True,return_counts=True)
        n=len(f);self.n=n
        self.A=(i[None,:]==np.arange(n)[:,None])/c[:,None]
        self.b=np.zeros((10000,n))
        np.add.at(self.b,(np.arange(10000)[:,None],np.random.default_rng(20261218).integers(n,size=(10000,n))),1)
        self.info=dict(rows=len(d),families=n,sources=dict(Counter(d.src)),by_family={k:(self.A@(d.src==k).to_numpy()).mean() for k in d.src.unique()})
    def ci(self,v):
        x=self.A@np.array(v,float)
        return [x.mean(),*np.quantile(self.b@x/self.n,[.025,.975])]
    def auc(self,t,p,matched=False,control=None):
        t=np.array(t,float);p=np.array(p,float);A=self.A;b=self.b
        valid=t[:,None]*(1-t)[None,:]
        if matched:
            def dist(x):
                a=np.asarray(x)
                return np.abs(a[:,None]-a[None,:])
            d=self.d
            valid*=((np.equal.outer(d.src.values,d.src.values))&np.not_equal.outer(d.family.values,d.family.values)&
                    (dist(d.G)<=.10)&(dist(d.R)<=.50))
        elif control is not None:
            values=np.asarray(control)
            valid*=np.equal.outer(values,values)
        den=A@valid@A.T
        win=.5+.5*np.sign(p[:,None]-p[None,:])
        num=A@(valid*win)@A.T
        db=((b@den)*b).sum(1)
        good=db>0
        if not den.sum():return None
        boots=((b@num)*b).sum(1)[good]/db[good]
        point=num.sum()/den.sum()
        if not matched and control is None:
            w=A.mean(0)
            assert np.isclose(point,roc_auc_score(np.r_[np.ones(len(t)),np.zeros(len(t))],np.tile(p,2),sample_weight=np.r_[w*t,w*(1-t)]))
        return dict(auc=[point,*np.quantile(boots,[.025,.975])],pairs=int(np.count_nonzero(valid)),families=int(((den.sum(1)+den.sum(0))>0).sum()),valid_boots=int(good.sum()))
def build():
    cases,att,_=load()
    rows=[];h=[]
    for (u,i),(r,_,v) in att.items():
        if r['T']<2:continue
        k=dict(uid=u,slot=i,src=u.split(':')[1],step=r['step'],family=r['family'],Y=int(r['Y']),N=r['T']-1,mc=r['mc'])
        if r['mc']:
            p=np.array(r['probs']);g=p[r['gold']];b=p.max()
            k.update(G=g,P=b,D=b-g,M=b-np.sort(p)[-2],winner=int(p.argmax()),options=len(p))
        rows.append(k);h.append(v)
    d=pd.DataFrame(rows);h=np.stack(h).astype(float);g=d.family.to_numpy()
    tr=np.flatnonzero(d.step<17);te=np.flatnonzero(d.step==17)
    assert len(tr)==1290 and len(te)==172 and not set(g[tr])&set(g[te])
    n=d.N.to_numpy()
    w=fit([h[tr]],n[tr],g[tr],True)
    assert np.allclose(w,np.load(here.parent/'horizon_g8_20261218/after_first_g8.npy'),atol=1e-9)
    R=np.full(len(d),np.nan)
    R[te]=score(w,h[te])
    for a,b in GroupKFold(5).split(tr,groups=g[tr]):
        i,j=tr[a],tr[b]
        assert not set(g[i])&set(g[j])
        R[j]=score(fit([h[i]],n[i],g[i],True),h[j])
    assert np.isfinite(R).all()
    d['R']=np.clip(R,1,4)
    d=d[d.mc].copy().reset_index(drop=True)
    d['long']=(d.N>=3).astype(int);d['risk']=d.long*(1-d.Y)
    d['wrong']=(d.D>0)&(d.M>0)
    d['src_mme']=(d.src=='mme').astype(int);d['G2']=d.G**2
    return d
def models(d):
    tr=d.step<17;te=~tr;train=d[tr];test=d[te].copy()
    g=Groups(test);out=dict(train=dict(rows=int(tr.sum()),families=train.family.nunique()),test=g.info)
    for target in ('Y','N','risk','long'):
        y=train[target].to_numpy();t=test[target].to_numpy()
        f=train.family.to_numpy()
        fixed=np.average(y,weights=wt(f))
        data=dict(mean=np.full(len(t),fixed))
        for key,fields in dict(G=['G'],D=['D'],R=['R'],GR=['G','R'],GRD=['G','R','D'],GRM=['G','R','M'],
                               ctrl=['G','G2','R','src_mme'],ctrlD=['G','G2','R','src_mme','D']).items():
            if target=='N' and key=='R':
                data[key]=test.R.values
                continue
            a=[train[[k]].to_numpy(float) for k in fields];b=[test[[k]].to_numpy(float) for k in fields]
            w=fit(a,y,f,target=='N')
            z=score(w,*b)
            data[key]=np.clip(z,1,4) if target=='N' else expit(z)
        losses={k:(p-t)**2 for k,p in data.items()}
        stats={k:dict(error=g.ci(losses[k]),pred=g.ci(p)[0],auc=g.auc(t,p) if target!='N' else None) for k,p in data.items()}
        comp={a+'-'+b:g.ci(losses[a]-losses[b]) for a,b in [('R','mean'),('G','mean'),('GR','G'),('GRD','GR'),('GRM','GR'),('ctrlD','ctrl'),('GRD','R')]}
        out[target]=dict(truth=g.ci(t),metrics=stats,diff=comp)
        for k,p in data.items():test[target+'_'+k]=p
    return out,test
def transitions(test):
    paths={(v['uid'],v['slot']):v for v in map(json.loads,(old/'paths.jsonl').open())}
    rows=[]
    for _,v in test.iterrows():
        x=paths[v.uid,v.slot];T=x['T'];t=x['top']
        assert T==v.N+1 and x['Y']==v.Y and x['family']==v.family
        assert v.winner==t[1] and abs(x['p_gold'][1]-v.G)<1e-8
        for i in range(1,T):
            P=x['confidence'][i];G=x['p_gold'][i];M=x['margin'][i]
            if M<=0 or P==G:continue
            rows.append(dict(uid=v.uid,slot=v.slot,family=v.family,src=v.src,t=i,b=5-i,G=G,P=P,M=M,D=P-G,
                R=v.R if i==1 else None,N=T-i,Y=v.Y,changed=int(t[i+1]!=t[i]),corrected=int(t[i+1]==x['gold']),
                locked=int(len(set(t[i:]))==1),ever=int(x['gold'] in t[i+1:]),risk=int((T-i)>=3 and not v.Y)))
    a=pd.DataFrame(rows)
    first=a[a.t==1]
    assert len(first)==sum(test.wrong)==82
    out={}
    for name,z in [('first',first),('short',first[first.R<2.5]),('long',first[first.R>=2.5])]+[(f't{i}',a[a.t==i]) for i in range(2,5)]:
        if z.empty:continue
        g=Groups(z);o=out[name]=dict(**g.info)
        for k in ['G','D','M','N','Y','changed','corrected','locked','ever','risk']:
            o[k]=dict(rate=g.ci(z[k]),sum=float(z[k].sum()))
        if name=='first':
            o['auc']={}
            for k in ['Y','changed','corrected','locked','ever','risk']:
                values=dict(negativeD=-z.D,negativeM=-z.M,G=z.G,R=z.R)
                if k in ('locked','risk'):values=dict(D=z.D,M=z.M,negativeG=-z.G,R=z.R)
                o['auc'][k]={j:dict(all=g.auc(z[k],p),matched=g.auc(z[k],p,matched=True)) for j,p in values.items()}
    g=Groups(a)
    out['depth_control']={k:g.auc(a[k],a.D if k=='locked' else -a.D,control=a.t) for k in ['changed','corrected','locked','Y']}
    a.to_csv(here/'transitions.csv',index=False)
    return out
if __name__=='__main__':
    d=build();out={}
    for key,z in [('all',d),('wrong',d[d.wrong])]:
        result,test=models(z)
        test.to_csv(here/(key+'.csv'),index=False)
        out[key]=result
    out['transitions']=transitions(d[d.step==17])
    save('metrics.json',out)
