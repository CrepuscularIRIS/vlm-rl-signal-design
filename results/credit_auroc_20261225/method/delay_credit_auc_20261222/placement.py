import itertools
from audit import *
# same signed amounts removed from each eligible donor, credited to previous or two-back.
f=read(D/'f4_scores.csv')
g=f.groupby(['uid','rep'])
f['eligible']=f.k>=4
f['spent']=np.where(f.eligible,.25*f.s,0)
f['near']=f.s-f.spent+g.spent.shift(-1).fillna(0)
f['far']=f.s-f.spent+g.spent.shift(-2).fillna(0)
f['half']=(f.near+f.far)/2
for name in ['near','far','half']:assert np.allclose(g[name].sum(),g.s.sum())
f['end2']=g.after.shift(-2)>f.before
f['recv']=f.nxt.notna()
for tag,num in [('MC',1),('SA',0)]:
 x=f[(f.mc==num)&(f['T']>=4)]
 for scope,sel,t in [('pair',x.recv,'end'),('instant',x['T']>=4,'now'),('three',x.k+2<=x['T'],'end2')]:
  auc(tag+'_'+scope,t,x[sel],['near','far','half','K0'])
 # within path differing delayed F4 labels, choose between candidate receivers of equal dose.
 rr=[]
 for (u,i),r in x.groupby(['uid','rep']):
  a=r[r.recv]
  for l,b in itertools.combinations(a.itertuples(),2):
   if b.end==l.end:continue
   rr.append(dict(sha=b.sha,bench=b.bench,**{k:.5+.5*np.sign((getattr(b,k)-getattr(l,k))*(int(b.end)-int(l.end))) for k in ['near','far','half','K0']}))
 macro(tag,'within',pd.DataFrame(rr),['near','far','half','K0'])
pd.DataFrame(out).to_csv(D/'placement.csv',index=False)
# only scores of *transferred amount*, not total, evaluated separately.
out.clear()
for m,t in [(1,'MC'),(0,'SA')]:
 x=f[(f.mc==m)&f.recv].copy()
 for label,condition in [('strict',x.late_only),('end',x.end),('later',x.later)]:
  x[label]=condition
  auc(t,label,x,['inPositive','inGate','inSoft','Next','Room'])
 # gate precision / sensitivity and prevalence; bootstrap fixed rules, all families
 w=weights(x.sha.nunique()); ix=pd.factorize(x.sha)[0]
 for label,cond in [('gate',x.gate),('soft',x.inSoft>0),('positive',x.inPositive>0)]:
  def c(y):return np.bincount(ix,weights=y)
  for name,b,a in [('precision',cond&x.late_only,cond),('sensitivity',cond&x.late_only,x.late_only),('prevalence',x.late_only,np.ones(len(x))),('false_alarm',cond&~x.late_only,~x.late_only)]:
   n=c(b);q=c(a)
   with np.errstate(invalid='ignore'):bs=w@n/(w@q)
   out.append(dict(panel=t,target=name,method=label,auc=n.sum()/q.sum(),lo=CI(bs)[0],hi=CI(bs)[1],n=q.sum(),positive=n.sum(),families=sum(q>0)))
pd.DataFrame(out).to_csv(D/'selection.csv',index=False)
