from stats import *
d=pd.read_csv(O.parent/'delay_credit_auc_20261222/f4_scores.csv',float_precision='round_trip').sort_values(['uid','rep','k'])
nxt=d.groupby(['uid','rep'])[['after','before','js','negH','tv','dp']].shift(-1)
x=pd.read_csv('deep.csv',float_precision='round_trip')
v=nxt[nxt.dp.notna()].reset_index(drop=True)
assert np.allclose(v.dp,x.signed) and (x.later==(v.after>v.before)).all()
x['js']=v.js;x['tv']=v.tv;x['abs']=v.dp.abs();x['entropy']=v.negH
x['posjs']=v.js*(v.dp>0);x['harm']=v.after<v.before;x['change']=v.after!=v.before
x['punc']=(x.level-v.dp)*(1-x.level+v.dp)
m=['gate','signed','positive','surplus','odds','soft','abs','js','tv','posjs','entropy','punc']
out=[];paths=[]
for flag,s in [('success',x[x.mc.eq(1)&x.y.eq(1)]),('failure',x[x.mc.eq(1)&x.y.eq(0)]),('short_success',x[x.mc.eq(0)&x.y.eq(1)]),('short_failure',x[x.mc.eq(0)&x.y.eq(0)])]:
    ms=m if not flag.startswith('short') else m[:7]
    for target in ['later','end','late_only','harm','change']:
        out+=stats(s,flag,target,ms)
    out+=stats(s[s.change],flag+'_direction','later',ms)
    out+=stats(s,flag,'later',ms,mode='path')
    for a in ms:
        q=s[s.groupby('path').gate.transform('max')>0]
        r=q.loc[q.groupby('path')[a].idxmax()]
        old=q.loc[q.groupby('path').gate.idxmax()]
        different=r.k.values!=old.k.values
        paths.append(dict(panel=flag,signal=a,n=len(r),later=r.later.sum(),harm=r.harm.sum(),end=r.end.sum(),proxy=r.late_only.sum(),changed=sum(different),families=r[different].fam.nunique(),gain=sum(r.later.values & ~old.later.values),loss=sum(~r.later.values & old.later.values),nonpositive=sum(r.signed<=0)))
pd.DataFrame(out).to_csv('deep_extended.csv',index=False)
pd.DataFrame(paths).to_csv('deep_extended_paths.csv',index=False)
