"""Paired family resampling and crossed predictions on identical event IDs."""
import pandas as pd,numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
P=Path('../action_likelihood_20261221/retest')
read=lambda p:pd.read_csv(p,float_precision='round_trip')
N=5000
out=[]
def run(tag,old,new,metrics,label='rise',unit='all'):
 assert np.array_equal(old.sha,new.sha) and len(old)==len(new)
 idx,nm=pd.factorize(old.sha);n=len(nm)
 w=np.vstack((np.ones(n),np.random.default_rng(20261225).multinomial(n,[1/n]*n,N)))
 def score(s,y,cluster=True):
    y=y.to_numpy(dtype=int);s=s.to_numpy(dtype=float)
    assert np.isfinite(s).all() and set(y)=={0,1}
    a,b=np.where(y)[0],np.where(1-y)[0];i=np.repeat(a,len(b));j=np.tile(b,len(a))
    if unit!='all':
        keep=old.uid.values[i]==old.uid.values[j]
        if unit=='path':keep &= old.rep.values[i]==old.rep.values[j]
        i=i[keep];j=j[keep]
    v=.5+.5*np.sign(s[i]-s[j])
    if not cluster:return v.mean()
    def r(q):
        t=np.bincount(idx[i]*n+idx[j],q,minlength=n*n).reshape(n,n)
        return np.sum((w@t)*w,axis=1)
    with np.errstate(invalid='ignore'):p=r(v)/r(None)
    if unit=='all':assert np.isclose(p[0],roc_auc_score(y,s))
    return p,len(i)
 for m in metrics:
    f,nf=score(old[m],old[label]);l,nl=score(new[m],new[label])
    d=l-f
    out.append(dict(sample=tag,target=label,match=unit,signal=m,n=len(old),families=n,flips=(old[label].values!=new[label].values).sum(),pairs_full=nf,pairs_latest=nl,full=f[0],latest=l[0],delta=d[0],lo=np.nanquantile(d[1:],.025),hi=np.nanquantile(d[1:],.975),latest_lo=np.nanquantile(l[1:],.025),latest_hi=np.nanquantile(l[1:],.975),valid=np.isfinite(d[1:]).sum(),old_signal_new_label=score(old[m],new[label],False),new_signal_old_label=score(new[m],old[label],False)))
for tag in ['F4','B','S']:
 if not Path(tag+'.csv').exists():continue
 old=read(P/(tag+'.csv'));new=read(tag+'.csv')
 keys=['uid','rep','k']
 def sort(x):return x.sort_values(keys).reset_index(drop=True)
 a,b=map(sort,[old,new])
 assert a[keys].equals(b[keys])
 if tag=='F4':
    for k,sub in [('MC',a.mc==1),('short',a.mc==0),('all',a.mc>=0),('first_change',(a.mc==1)&(a.k==2)),('deeper',(a.mc==1)&(a.k>2))]:
        ms=['dp','dlog','trace','binary_brier','post','wrap']+(['odds','top','negH','margin','logmargin','tv','js','kl']if k not in ('short','all')else[])
        run(k,a[sub],b[sub],ms); 
        if k=='MC':
            run(k,a[sub],b[sub],ms,unit='path')
            if b[sub].p_resid.notna().all():run(k,a[sub],b[sub],['p_resid','p_text','detail','gray'])
    x,y=map(sort,[read('../delay_credit_auc_20261222/f4_scores.csv'),read('f4_scores.csv')])
    assert x[keys].equals(y[keys])
    for name,df in [('full',x),('latest',y)]:
        df['next_pos']=df.nxt.clip(lower=0)
        df['echo']=df.next_pos*4*df.post*(1-df.post)
        df['next_abs']=df.nxt.abs()
        df['next_odds']=df.groupby(['uid','rep']).odds.shift(-1)
        df['fixed']=df.gate*(df.groupby(['uid','rep']).gate.cumsum()==1)
        df['U']=4*df.post*(1-df.post)
    for mask,t in [(x.mc==1,'windows'),((x.mc==1)&(x.y==1),'success'),((x.mc==1)&(x.y==0),'failure')]:
        z=mask&x.nxt.notna();assert (x.nxt.notna()==y.nxt.notna()).all()
        for lab in ['later','late_only','end']:
            run(t,x[z],y[z],['next_pos','fixed','gate','nxt','next_abs','U','echo','dp','next_odds'],lab)
 else:
    for label in ['touch','cov90','shift']:
        run(tag,a,b,['dp','odds','dlog','box','cap','full','abs_box','js','kl','tv','abs_dp','post'],label)
pd.DataFrame(out).to_csv('matched.csv',index=False)
