from echo import *
from k8 import fast
from sklearn.metrics import roc_auc_score
z=read('endpoints.csv').merge(read_l(),on='id')
t=z[z.gate_pick&(z.k<4)].copy()
out=[]
for (mode,y),q in t.groupby(['mode','y']):
 for arm in ['force','free']:
    lo=q[arm]-q[arm+'_swap_bad'];hi=q[arm]+q[arm+'_real_bad']
    v=(q[arm+'_real_y']/(1-q[arm+'_real_bad'])-q[arm+'_swap_y']/(1-q[arm+'_swap_bad'])).dropna()
    out.append(dict(reader=mode,y=y,arm=arm,n=len(q),L=q[arm].mean(),lower=lo.mean(),upper=hi.mean(),pos=sum(lo>0),neg=sum(hi<0),status_uncertain=sum((lo<=0)&(hi>=0)&(lo<hi)),valid=len(v),valid_L=v.mean(),valid_mis_auc=roc_auc_score(v*(2*y-1)<0,q.loc[v.index,'echoG'])))
b=pd.DataFrame(out);b.to_csv('bounds.csv',index=False);print(b.query('arm=="free"').round(3).to_string(index=False))
d=read('deep_states.csv')
o=read('outcomes.csv.gz').query('mode=="actor" and arm=="free" and j<4 and stop==False')
r=o.groupby('id').invalid.mean();d['bad']=d.id.map(r)
assert d.bad.isna().equals(d.QC.isna()) and d.QC.notna().sum()==141
d[d.QC.isna()].to_csv("no_continuation.csv",index=False)
d=d.dropna(subset=["QC"]).copy()
assert np.isfinite(d.bad).all()
d['qc_valid']=d.QC/(1-d.bad)
print('changed positive status possible',sum((d.gain<=0)&(d.gain+d.bad>0)))
s=d.dropna(subset=['qc_valid'])
a=fast(s,(s.qc_valid>s.S).values,['p','u','cont','locate','dp','odds','gate_pick'],'uid')
pd.DataFrame(a).to_csv('valid_deep.csv',index=False)
print(pd.DataFrame(a).iloc[:,:8].round(3).to_string(index=False))
print('Q_C-S jump, paired alternative F4 disagreement',sum(((d.QC>d.S)!=(d.QC>d.S2))&d.S2.notna()))
