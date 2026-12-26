import pandas as pd,numpy as np
a=pd.read_csv('three_arm.csv');s=pd.read_csv('three_arm_steps.csv')
a['gain']=a.Fdelta>0;a['harm']=a.Fdelta<0
out=[]
for scope,z in [('all',a),('exclude_91_95',a[~a.uid.isin(['o3bench:91','o3bench:95'])]),('multi',a[a['T']>=2])]:
 for h in [.05,.10,.20]:
  for state,x in z.groupby(np.select([(z.prev>h)&(z.gap>h),z.gap>h,z.prev>h],['both','only_end','only_prev'],'neither')):
   out.append([scope,h,state,len(x),x.uid.nunique(),x.gain.sum(),x.harm.sum(),x.Fraw.sum(),x.Fneutral.sum(),x.mlast.mean()])
b=pd.DataFrame(out,columns='scope threshold pattern paths questions improve harm raw neutral mlast'.split());b.to_csv('persistent_gaps.csv',index=False)
print(b[(b.pattern=='both')|(b.threshold==.1)].round(3).to_string(index=False))
x=a[(a.prev>.1)&(a.gap>.1)]
print(x[['arm','uid','T','Fraw','Fneutral','prev','gap','rlast','mlast']].round(3).to_string(index=False))
print('recheck',x.groupby('uid').Fdelta.sum())
print('conflicts',s[(s.k>=1)&(s.raw_step<-.1)&(s.neutral_step>.1)].round(3).to_string(index=False))
print(a[(a.rpeak<.7)&(a.mpeak>=.7)][['uid','arm','Fraw','Fneutral']])
print(a.groupby('arm')['T'].sum())
def compare(x,tag):
 d=x.mlast-x.rlast;e=x.mprev-x.rprev
 for h in [.05,.1,.2]:
  for key,mask in {'m_end':x.mlast>h,'m_both':(x.mlast>h)&(x.mprev>h),'gap_both':(d>h)&(e>h),'gap_end':d>h,'m_both_other':(x.mlast>h)&(x.mprev>h)&~((d>h)&(e>h))}.items():
   v=x[mask]
   r=[tag,h,key,len(v),v.uid.nunique(),v.mlast.mean(),v.rlast.mean()]
   if tag=='three':r.extend([v.gain.sum(),v.harm.sum(),v.Fraw.sum(),v.Fneutral.sum(),None])
   else:r.extend([None]*4+[v.y.sum()])
   more.append(r)
more=[]
compare(a,'three')
compare(pd.read_csv('B16.csv.gz').query('kind=="G2" and n>=2'),'B16')
v=pd.DataFrame(more,columns='sample threshold field n q mlast rlast improve harm raw neutral y'.split());v.to_csv('gap_control.csv',index=False)
print(v[v.threshold==.1].round(3).to_string(index=False))
