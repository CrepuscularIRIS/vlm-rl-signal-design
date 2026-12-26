from audit import *
import itertools
f=pd.read_csv(D/'f4_scores.csv',float_precision='round_trip')
def extend(q):
 q=q.copy()
 q['Negative']=q.Signed-q.Positive+q.K0
 q['Net2']=q.s+q.nxt
 q['Half']=q.s+.5*q.nxt
 q['Post']=np.where(q.mc==1,q.post,np.log(q.post))
 q['Second']=q.Post+q.nxt
 q['Drop']=(-q.nxt).clip(lower=0)
 q['Early']=q.s+.25*q.nxt
 q['Inc']=q.inSoft
 q['Simple']=q.inPositive
 q['Hard']=q.inGate
 return q
for m,tag in [(1,'MC'),(0,'SA')]:
 x=extend(f[(f.mc==m)&f.nxt.notna()])
 x['future_drop']=(x.nextF<x.before)&(x.nextF<x.prevF)&(x.after>=x.before)
 for t in ['end','now','late_only','y']:
  auc(tag,t,x,['K0','Signed','Negative','Net2','Early','Half','Post','Second'])
 auc(tag,'late_only',x,['Simple','Inc','Hard'])
 x['permutationRisk']=x.gate
 auc(tag,'future_drop',x,['Drop'])
 # frozen number of top windows per sample, family bootstrap on the selected window records
 print(tag,'gate',x.groupby('gate')[['now','end','later','late_only','y']].agg(['size','sum']).to_dict())
 # split (d1,d2) where earlier OR later has larger F4 gain; a descriptive timing diagnostic
 for t,v in x.groupby('bench'):
  print(t,'gate',v.gate.sum(),len(v))
for col in ['raw','neutral']:
 a=extend(read(D/(col+'_first.csv')).query('k==2 and T>=3'))
 names=['K0','Signed','Positive','Gate','Soft','Negative','Half','Net2','Next','Peak','Inc','Second']
 rows=[]
 for sha,r in a.groupby('sha'):
  if r.y.nunique()<2:continue
  sc=r[names].to_numpy(); Y=r.y.to_numpy()
  win,loss=np.where(Y[:,None]>Y)
  values=(1+np.sign(sc[win]-sc[loss]))/2
  rows.extend(dict(sha=sha,bench=r.iloc[0].bench,**dict(zip(names,z))) for z in values)
 p=pd.DataFrame(rows)
 macro(col,'Y',p,names)
 macro(col,'Y-Signed',p,['Signed']+[n for n in names if n!='Signed'])
 assert np.allclose(p[base],pd.read_csv(D/f'pairs_{col}_two.csv')[base])
 print(col,'raw denominator',len(a),a.sha.nunique(),'mixed paths',a.sha.isin(p.sha).sum(),'mixed bins',a[a.sha.isin(p.sha)].groupby('bench').gate.agg(['sum','size']).to_dict())
 print(col,'family changes',np.sign(p.groupby('sha').Signed.mean()-p.groupby('sha').K0.mean()).value_counts().to_dict())
 print(col,'raw overlap with F4',len(set(a.sha)&set(f.sha)))
 q=pd.read_csv(D/'g8_by_item.csv.gz')
 print(col,'raw overlap across training',len(set(a.sha)&set(q.sha)),len(set(p.sha)&set(q.sha)))
 print(col,'pair flips',p.groupby(['K0','Signed']).size().to_dict())
 # matched evidence on competing assignments of third knife to second vs fourth
 a4=read(D/(col+'_first.csv')).query('T>=4')
 orig=read(C/'commit_retest_20261215/trajectory.csv.gz')
 field=col+'G0_body'
 mat=orig.pivot(index=['uid','rep'],columns='k',values=field)
 for t in (3,4):
  key=pd.MultiIndex.from_frame(a4[['uid','rep']]);a4['v'+str(t)]=mat.loc[key,t].to_numpy()
 v,w=a4.v3,a4.v4
 far=np.where(a4.mc==1,w-v,np.log(w)-np.log(v))
 a4['distant']=a4.s+.25*far
 a4['far_only']=far
 a4['half_pair']=a4.s+.125*(far+a4.nxt)
 a4['near_only']=a4.nxt
 h=[];names2=['Signed','K0','distant','half_pair','near_only','far_only']
 for sha,r in a4.groupby('sha'):
  if r.y.nunique()<2:continue
  sc=r[names2].to_numpy(); Y=r.y.to_numpy()
  win,loss=np.where(Y[:,None]>Y)
  values=(1+np.sign(sc[win]-sc[loss]))/2
  h.extend(dict(sha=sha,bench=r.iloc[0].bench,**dict(zip(names2,z))) for z in values)
 macro(col,'distance',pd.DataFrame(h),names2)
# Training token sanity check, independent of outcome ranking
t=read(M/'action_likelihood_20261221/competition_delay/turns.csv')
g=t.groupby(['qid','i']);assert (t.t==g.cumcount()+1).all()
t['amt']=.25*np.minimum(t.n,g.n.shift().fillna(0))*t.orig
t['signed']=t.orig+(g.amt.shift(-1).fillna(0)-t.amt)/t.n
assert np.allclose(t.signed,t.orig_send)
t['err']=t.n*(t.signed-t.orig)
print('token mass err',abs(g.err.sum()).max(),'changed',sum(abs(t.signed-t.orig)>1e-7),'N',len(t),'cross',sum((t.base+t.orig)*(t.base+t.signed)<0),'abs ratio',(t.signed*t.n).abs().sum()/(t.orig*t.n).abs().sum())
print('overlap',len(set(q[q.run=='SG'].sha)&set(q[q.run=='K0'].sha)),len(set(q.sha)&set(f.sha)))
pd.DataFrame(out).to_csv(D/'stress.csv',index=False)
