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
pd.DataFrame(out).to_csv(D/'stress.csv',index=False)
