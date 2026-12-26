"""Existing B16 selected mixed-group success paths. No new sampling or training."""
from pathlib import Path
import pandas as pd, numpy as np
D=Path(__file__).resolve().parent
x=pd.read_csv(D/'f4_scores.csv',float_precision='round_trip').query('mc==1 and y==1 and nxt==nxt').sort_values(['uid','rep','k'])
rows=[]; stats=[]
for (uid,rep),a in x.groupby(['uid','rep']):
 assert a.k.min()==2 and a.gate.sum()<=1
 z={'sha':a.sha.iloc[0],'bench':a.bench.iloc[0],'uid':uid,'rep':rep,'windows':len(a),'hit':a.gate.any(),'best':a.nxt.max(),'ties':(a.nxt==a.nxt.max()).sum()}
 for j,b in [('gate',a[a.gate]),('peak',a.loc[[a.nxt.idxmax()]]),('last',a.tail(1)),('random',a)]:
  for l in ('late_only','end','later','k'):z[l+'_'+j]=b[l].mean()
 rows.append(z)
p=pd.DataFrame(rows)
assert len(p)==142 and p.hit.sum()==43
p.to_csv(D/'simple_windows.csv',index=False)
for panel,s in [('all',p),('multiple',p[p.windows>1]),('gate',p[p.hit]),('other',p[~p.hit]),('top43',p.nlargest(43,'best'))]:
 print(panel,len(s),s.sha.nunique(),s.bench.value_counts().to_dict(),'ties',sum(s.ties>1),'nonpositive',sum(s.best<=0),'same_last',sum(s.k_peak==s.k_last),'same_gate',sum(s.k_peak==s.k_gate))
 for t in ['end','late_only','later']:
  for method in (['gate','last','random'] if panel=='gate' else ['last','random']):
   a,b=s[t+'_peak'],s[t+'_'+method]
   d=a-b
   f=d.groupby(s.sha).mean()
   lo,hi=np.quantile(np.random.default_rng(20261222).choice(f.values,(10000,len(f))).mean(1),[.025,.975])
   stats.append(dict(panel=panel,target=t,ref=method,n=len(s),families=len(f),peak_count=a.sum(),ref_count=b.sum(),wins=sum(d>0),losses=sum(d<0),family_delta=f.mean(),lo=lo,hi=hi))
q=pd.DataFrame(stats)
q.to_csv(D/'simple_windows_deltas.csv',index=False)
print(q.query('target!="later" and ref!="random"').round(3).to_string(index=False))
