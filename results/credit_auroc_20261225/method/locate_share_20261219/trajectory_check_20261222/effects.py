import pandas as pd,numpy as np,json
z=pd.read_json('pairs.jsonl',lines=True)
x=pd.read_json('requests.jsonl',lines=True)
q=x[(x.k==1)&(x.end!='length')].copy()
q['R']=q.Y+.1*q.end.eq('answer')
g=q.groupby('uid').R
q['outcome']=(q.R-g.transform('mean'))/(g.transform('std')+1.e-6)
z=z.merge(q[['uid','rep','outcome']],on=['uid','rep'],how='left',validate='m:1')
assert (z.outcome.isna()==(z.end=='length')).all()
z['total']=z.outcome+z.base;z['total2']=z.outcome+z.back
tau=.06209738914294238
z['strong']=(z.dp<-tau)&(z.post2>z.pre+tau)
z['total_flip']=(z.total<0)&(z.total2>0)
z['total_lose']=(z.total>0)&(z.total2<0)
print(z.groupby('strong').size())
z[['uid','rep','k','geo','Y','pre','post','post2','dp','dp2','base','base2','back','outcome','total','total2','flip','lose','total_flip','total_lose','strong','trigger','later','p_mid']].to_csv('effects.csv',index=False)
arr=[]
for key,f in [('all_eligible',z[z.base.notna()]),('cross',z[z.cross&z.base.notna()]),('strong',z[z.strong]),('trigger71',z[z.trigger==1]),('first_cross',z[z.cross&(z.k==1)&z.base.notna()]),('flip',z[z.flip]),('lose',z[z.lose])]:
 for y,d in [('all',f),('correct',f[f.Y==1]),('wrong',f[f.Y==0])]:
  arr.append(dict(scope=key,out=y,n=len(d),families=d.family.nunique(),zoom=(d.geo=='zoom').sum(),disjoint=(d.geo=='disjoint').sum(),neg=(d.base<0).sum(),flip=d.flip.sum(),lose=d.lose.sum(),neg_total=(d.total<0).sum(),neg_total2=(d.total2<0).sum(),total_flip=d.total_flip.sum(),total_lose=d.total_lose.sum()))
d=pd.DataFrame(arr);print(d.iloc[:12].to_string(index=False))
d.to_csv('effects_summary.csv',index=False)
print(z[z.strong&z.Y.eq(1)&(z.total<0)][['uid','rep','k','base','back','outcome','total','total2','geo']].round(3).to_string(index=False))
full=x.merge(q[['uid','rep','outcome']],on=['uid','rep'],how='inner',validate='m:1')
p=full.groupby(['uid','rep']).base
full['back']=full.base-.25*full.base*(full.k>1)+.25*p.shift(-1).fillna(0.)
full['total']=full.outcome+full.base
full['after']=full.outcome+full.back
full['direction']=np.select([(full.total<0)&(full.after>0),(full.total>0)&(full.after<0)],['up','down'],'keep')
assert np.allclose(full.groupby(['uid','rep'])['back'].sum(),p.sum())
ix=['uid','rep','k']
assert np.allclose(z[z.base.notna()].sort_values(ix).back,full[full.k<full.n].sort_values(ix).back)
full[['uid','rep','k','n','Y','base','outcome','back','total','after','direction']].to_csv('all_turns.csv',index=False)
print(pd.crosstab([full.Y,full.k==full.n],full.direction))
print(full[(full.uid.str.endswith('_9039'))&(full.rep==7)][['k','base','outcome','total','back','after']])
