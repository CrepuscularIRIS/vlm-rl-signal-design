from dataset import P
import pandas as pd,numpy as np
import sys
from stats import out,report
d=pd.read_csv(P/'F4.csv',float_precision='round_trip')
for tag,m in [('mc',1),('short',0)]:
 z=d[d.mc==m].copy()
 keys=['dp','dlog','trace']+(['margin','logmargin','odds'] if m else [])
 for s in keys:
  g=z.groupby(['uid','rep'])
  now=z[s];nxt=g[s].shift(-1).fillna(0);nxt2=g[s].shift(-2).fillna(0)
  z['delay25']=.75*now+.25*nxt # k>=2, first turn absent, still moves 25% to it
  z['trace3']=(now+.8*nxt+.64*nxt2)/(1+.8*z.after1.notna()+.64*z.after2.notna())
  z['himpo_smooth']=z[s].groupby([z.uid,z.rep]).transform(lambda x:x.iloc[::-1].ewm(alpha=.5,adjust=False).mean().iloc[::-1])
  # Redistribute only among the recorded suffix, normalizing by the sum of absolute changes.
  total=g[s].transform(lambda x:abs(x).sum())
  z['local_share']=now/total.replace(0,1)
  z['long_share']=z.local_share.abs()*np.sign(g[s].transform('sum'))
  z['sum_future']=now.iloc[::-1].groupby([z.uid,z.rep]).cumsum().iloc[::-1]
  cols=[s,'delay25','trace3','himpo_smooth','local_share','long_share','sum_future']
  report(tag,'credit_'+s,z,'rise',cols)
  v=z[z.after1.notna()].copy()
  v['end_gain']=(v.after1>v.before).astype(int)
  report(tag,'paired_instant_'+s,v,'rise',cols[:2])
  report(tag,'paired_end_'+s,v,'end_gain',cols[:2])
  if s=='dp':
   for k in range(1,4):
    xx=z[z.k==k+1]
    report(tag,'k'+str(k+1),xx,'rise',keys)
a=pd.DataFrame(out,columns='tag scope label signal n pos families pos_fam neg_fam pairs auc lo hi baseline diff dlo dhi valid'.split())
a.to_csv(P/'delay_auc.csv',index=False)
print(a.query("tag=='mc' and scope.str.startswith('credit_')").pivot(index='scope',columns='signal',values='auc').round(3).to_string())
