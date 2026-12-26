from stats import out,report
from dataset import P
import pandas as pd
for tag in ['B','S','mc']:
 d=pd.read_csv(P/(tag+'.csv' if tag!='mc' else 'F4.csv'),float_precision='round_trip')
 if tag=='mc':d=d[d.mc==1]
 print(tag,'opposite',int((d.dp*d.margin<0).sum()),int((d.dp*d.logmargin<0).sum()),len(d))
 for lab in (['touch','cov90'] if tag!='mc' else ['rise']):
  for ref in ['odds','trace','dlog']:
   cs=[ref]+[s for s in ['dlog','trace','odds','margin','logmargin'] if s!=ref]
   report(tag,'vs_'+ref,d,lab,cs)
  # Same source and same starting Gold decile
  from stats import core
  report(tag,'pre_decile_bench',d.assign(bucket=(10*d.pre).astype(int)),lab,core,['bench','bucket'])
a=pd.DataFrame(out,columns='tag scope label signal n pos families pos_fam neg_fam pairs auc lo hi baseline diff dlo dhi valid'.split())
a.to_csv(P/'contrasts.csv',index=False)
print(a.query("scope=='vs_odds' and signal in ['logmargin','margin','trace']").loc[:,['tag','label','signal','diff','dlo','dhi']].round(4).to_string(index=False))
