from pathlib import Path
import json,pandas as pd,numpy as np,re
x=pd.read_json('requests.jsonl',lines=True).sort_values(['uid','rep','k'])
assert len(x)==1643 and x.groupby(['uid','rep']).ngroups==432
keys=['uid','rep']
y=x.copy()
y['k']-=1
z=x.merge(y,on=keys+['k'],suffixes=('','2'),validate='1:1')
def geo(a,b):
 l,t,r,d=a;L,T,R,D=b
 if min(r,R)<=max(l,L) or min(d,D)<=max(t,T):return 'disjoint'
 if a==b:return 'repeat'
 if l<=L and t<=T and R<=r and D<=d:return 'zoom'
 if L<=l and T<=t and r<=R and d<=D:return 'widen'
 return 'overlap'
z['geo']=[geo(a,b) for a,b in zip(z.box,z.box2)]
z['prev_ref']=[str(a) in b for a,b in zip(z.k,z.ref2)]
z['prev_source']=[b=='observation_'+str(a) for a,b in zip(z.k,z.source2)]
z['orig_ref']=z.caption2.str.contains(r'\boriginal_image\b',case=False)
z['plan']=z.caption2.str.contains(r"\b(?:I(?:[’']ll| will| need to| want to| should| can| now| must)?|let me)\s+(?:also |now |then |next |first |further |again |instead |closely |directly |separately )*(?:crop|re-?crop|check|zoom|inspect|examine|compare|look|verify|go|return|focus|enlarge|re-?examine|take|use|move|shift|confirm|expand|locate|see|find|read|search|isolate|widen|switch|review)\b",case=False)
tau=.06209738914294238
z['trig']=(z.dp.abs()<=tau)&(z.post2-z[['pre','post']].max(axis=1)>tau)
z['cross']=(z.dp<0)&(z.post2>z.pre)
z['passmid']=z.mid2-z[['pre','post']].max(axis=1)>tau
z['back']=z.base+.25*z.base2-.25*z.base*(z.k>1)
z['flip']=(z.base<0)&(z.back>0)
z['lose']=(z.base>0)&(z.back<0)
z['caption_delta']=z.mid2-z.post
z['remainder']=z.post2-z.mid2
w=pd.read_csv('../delay_room/windows.csv')
v=pd.read_csv('../delay_room/visual.csv')
z=z.merge(w[keys+['k','P0','P1','next_P1','before','after','next_before','next_after','trigger','net2','later']],on=keys+['k'],how='left',validate='1:1')
z=z.merge(v[keys+['k','p_mid','p_post','p_old','p_detail','p_visual','old_net','grey_net','caption_net']],on=keys+['k'],how='left',validate='1:1')
f=z[z.trigger.notna()]
assert len(f)==541 and (f.trig==f.trigger).all() and np.allclose(f.P1,f.post) and np.allclose(f.P0,f.pre) and np.allclose(f.next_P1,f.post2)
a=z[z.p_mid.notna()]
assert len(a)==29 and np.allclose(a.p_mid,a.mid2) and (a.passmid==a.caption_net).all()
print('first',len(x[x.k==1]),'payload bbox first',x.bboxfirst.sum(),'same prefix post first',x[x.k>1].prefix.duplicated().sum(), 'ends',x.drop_duplicates(keys).end.value_counts().to_dict())
out=[]
for name,d in [('all',z),('first',z[z.k==1]),('later',z[z.k>1]),('trig',z[z.trig]),('negative_gain',z[z.cross]),('flips',z[z.flip]),('negative_flips',z[z.lose]),('full_F4',f),('71',f[f.trig]),('29',a),('cross_first',z[z.cross&(z.k==1)])]:
 row=dict(set=name,N=len(d),fam=d.family.nunique(),**{s:int(d[s].sum()) for s in ['plan','prev_ref','orig_ref','prev_source','trig','cross','flip','lose','Y']},**{g:int((d.geo==g).sum()) for g in ['zoom','disjoint','widen','overlap','repeat']},mid=d.mid2.notna().sum(),over=d.passmid.sum(),exact=d.exact.notna().sum())
 out.append(row)
print(pd.DataFrame(out).to_string(index=False))
pd.DataFrame(out).to_csv('counts.csv',index=False)
print('71',pd.crosstab(f[f.trig].geo,np.sign(f[f.trig].later)))
print('29',pd.crosstab(a.passmid,[a.old_net,a.grey_net]),a.groupby('passmid').family.nunique())
print('71 changes',pd.crosstab(f[f.trig].flip,np.sign(f[f.trig].later)), 'old gain opt',f[f.trig].base.lt(0).sum())
print('same caption',x[x.k==1].groupby(['uid','caption']).size().value_counts(),'same bbox',x[x.k==1].groupby(['uid',x[x.k==1].box.astype(str)]).size().value_counts())
z.to_json('pairs.jsonl',lines=True,orient='records',force_ascii=False,double_precision=14)
z.drop(columns=['req','req2','exact','exact2','trace','trace2','submit2','question2']).to_csv('pairs.csv',index=False)
