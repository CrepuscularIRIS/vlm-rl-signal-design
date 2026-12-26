from pathlib import Path
import json,pandas as pd,numpy as np,itertools
from sklearn.metrics import roc_auc_score
files={'archived':Path('../delay_credit_auc_20261222/f4_scores.csv'),'latest':Path('f4_scores.csv')}
read=lambda f:pd.read_csv(f,float_precision='round_trip').sort_values(['uid','rep','k']).reset_index(drop=True)
q={s:read(p) for s,p in files.items()}
a,b=q.values()
keys=['uid','rep','k','sha','y','mc']
assert a[keys].equals(b[keys])
if Path('records/ext').exists() and len(list(Path('records/ext').glob('*.json')))==71:
 d=[]
 for f in Path('records/ext').glob('*.json'):
    t=json.load(f.open())
    new={r['id']:r for r in json.load(open('records/expanded/'+f.name))['items']}
    for v in t['items']:
        z=dict(uid=v['uid'],rep=v['rep'],k=v['k'])
        for side,k in [('pre','before'),('post','after')]:
            w=v['answers'][side];z[k]=sum(r['Y'] for r in w)
            assert len(w)==4 and all(r['nimg']==v['k']+(side=='post') for r in w)
            assert [r['seed'] for r in w]==[r['seed'] for r in new[v['id']]['answers'][side]]
        d.append(z)
 c=a.drop(columns=['before','after']).merge(pd.DataFrame(d),on=keys[:3],validate='1:1')
 assert c[keys].equals(a[keys])
 g=c.groupby(keys[:2]);c['now']=c.after>c.before;c['nextF']=g.after.shift(-1);c['prevF']=g.before.shift(-1);c['end']=c.nextF>c.before;c['later']=c.nextF>c.prevF;c['late_only']=~c.now&c.end&c.later
 c.to_csv('full_same_engine.csv',index=False)
 q['full_repeat']=c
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
pd.DataFrame(out).to_csv('placement_cross.csv',index=False);pd.DataFrame(flips).to_csv('flips.csv',index=False)
print(pd.DataFrame(out).round(3).to_string(index=False))
