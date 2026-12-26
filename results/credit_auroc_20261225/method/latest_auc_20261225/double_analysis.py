from pathlib import Path
import json,pandas as pd,numpy as np,itertools
from sklearn.metrics import roc_auc_score
files={'archived':Path('../delay_credit_auc_20261222/f4_scores.csv'),'latest':Path('f4_scores.csv')}
read=lambda f:pd.read_csv(f,float_precision='round_trip').query('mc==1').sort_values(['uid','rep','k']).reset_index(drop=True)
q={s:read(p) for s,p in files.items()}
a,b=q.values()
keys=['uid','rep','k','sha','y','mc']
assert a[keys].equals(b[keys])
raw=pd.DataFrame([r for f in Path('double').glob('*.json') for r in json.load(f.open())])
v=raw[raw.arm=='full'].merge(raw[raw.arm=='latest'],on=['uid','rep','k','seed','side','id'],validate='1:1')
assert len(raw)==12592 and len(v)==6296 and v.images_y.eq(2).all()
v['test']=np.where(v.images_x==2,'identical','changed')
v['flip']=v.Y_x.ne(v.Y_y);v['text_same']=v.text_x.eq(v.text_y)
v.groupby('test').agg(n=('flip','size'),flips=('flip','sum'),same=('text_same','sum'),full_valid=('valid_x','sum'),latest_valid=('valid_y','sum'),full_yes=('Y_x','sum'),latest_yes=('Y_y','sum')).to_csv('double_pairs.csv')
for label,sub in raw.groupby('arm'):
 z=sub.groupby(keys[:3]+['side']).Y.agg(['size','sum'])
 assert z['size'].eq(4).all()
 c=(a if label=='full' else b).drop(columns=['before','after']).merge(z['sum'].unstack().rename(columns={'pre':'before','post':'after'}).reset_index(),on=keys[:3],validate='1:1')
 assert c[keys].equals(a[keys])
 g=c.groupby(keys[:2]);c['now']=c.after>c.before;c['nextF']=g.after.shift(-1);c['prevF']=g.before.shift(-1);c['end']=c.nextF>c.before;c['later']=c.nextF>c.prevF;c['late_only']=~c.now&c.end&c.later
 q[label+'_local']=c
 c.to_csv('local_'+label+'_labels.csv',index=False)
out=[];flips=[]
for name,y in q.items():
 for k,r in q.items():
    for flag,s in [('now',y.mc==1),('end',(y.mc==1)&y.nxt.notna()),('late_only',(y.mc==1)&(y.y==1)&y.nxt.notna())]:
        flips.append(dict(left=name,right=k,target=flag,n=s.sum(),both=(y[flag]&r[flag]&s).sum(),only_l=(y[flag]&~r[flag]&s).sum(),only_r=(r[flag]&~y[flag]&s).sum()))
 for score,x in list(q.items())[:2]:
    z=x.copy()
    z['spent']=np.where(z.k>=4,.25*z.s,0)
    g=z.groupby(keys[:2])
    z['near']=z.s-z.spent+g.spent.shift(-1).fillna(0)
    z['far']=z.s-z.spent+g.spent.shift(-2).fillna(0)
    z['half']=(z.near+z.far)/2
    z['label']=y.end
    m=['K0','near','far','half']
    rr=[]
    for (u,i),r in z[(z.mc==1)&(z['T']>=4)&z.nxt.notna()].groupby(keys[:2]):
        for l,b in itertools.combinations(r.itertuples(),2):
            if b.label==l.label:continue
            rr.append(dict(sha=l.sha,source=l.bench,**{k:.5+.5*np.sign((getattr(b,k)-getattr(l,k))*(int(b.label)-int(l.label)))for k in m}))
    d=pd.DataFrame(rr);r=d.groupby('sha')[m].mean();n=len(r)
    w=np.random.default_rng(20261222).multinomial(n,[1/n]*n,size=10000)
    bs=w@r.values/n;mu=r.mean()
    mask=(y.mc==1)&(y.y==1)&y.nxt.notna()
    row=dict(score=score,labels=name,events=mask.sum(),positives=y.late_only[mask].sum(),donation_auc=roc_auc_score(y.late_only[mask],z.nxt[mask].clip(lower=0)),instant_odds=roc_auc_score(y.now[y.mc==1],z.odds[y.mc==1]),pairs=len(d),families=n,changed=(d.near!=d.K0).sum(),help=(d.near>d.K0).sum(),hurt=(d.near<d.K0).sum(),**mu.to_dict())
    row.update(delta=mu.near-mu.K0,lo=np.quantile(bs[:,1]-bs[:,0],.025),hi=np.quantile(bs[:,1]-bs[:,0],.975),loo_min=((sum(r.near-r.K0)-(r.near-r.K0))/(n-1)).min(),loo_max=((sum(r.near-r.K0)-(r.near-r.K0))/(n-1)).max())
    out.append(row)
pd.DataFrame(out).to_csv('double_cross.csv',index=False);pd.DataFrame(flips).to_csv('double_flips.csv',index=False)
print(pd.DataFrame(out).round(3).to_string(index=False))
# cluster-weighted ROC including ties, exactly matches sklearn point AUC
def wa(y,sc,W):
 s=np.argsort(sc);w=W[:,s];v=y[s]
 i=np.flatnonzero(np.r_[True,np.diff(sc[s])!=0])
 p=np.add.reduceat(w*v,i,axis=1);n=np.add.reduceat(w*(1-v),i,axis=1)
 with np.errstate(invalid='ignore'):return (p*(n.cumsum(1)-.5*n)).sum(1)/(p.sum(1)*n.sum(1))
summ=[]
a,b=q["archived"],q["latest"]
for flag,keep in [('late_only',(a.y==1)&a.nxt.notna()),('now',a.mc==1)]:
 fam,idx=np.unique(a[keep].sha,return_inverse=True);N=len(fam)
 W=np.vstack([np.ones(N),np.random.default_rng(20261225).multinomial(N,[1/N]*N,5000)])[:,idx]
 def run(x,y):
    sc=(x.nxt[keep].clip(lower=0) if flag=='late_only' else x.odds[keep]).values
    return wa(y[flag][keep].values.astype(float),sc,W)
 for u,v in [('archived','latest'),('full_local','latest_local')]:
    r,s=q[u],q[v]
    left=run(a,r);right=run(b,s)
    for k,d in dict(full=left,latest=right,delta=right-left,labels_only=run(a,s)-left,features_at_latest=right-run(a,s)).items():
        lo,hi=np.nanquantile(d[1:],[.025,.975])
        summ.append([flag,u,k,len(idx),N,d[0],lo,hi])
pd.DataFrame(summ,columns=['label','run','measure','n','families','point','lo','hi']).to_csv('double_uncertainty.csv',index=False)
