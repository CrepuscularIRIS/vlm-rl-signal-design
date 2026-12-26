import pandas as pd,numpy as np
from stats import out,report
from dataset import P
for tag in ('B','S'):
 d=pd.read_csv(P/(tag+'.csv'),float_precision='round_trip')
 old=pd.read_csv(P.parent/'action_likelihood_20261221'/(tag+'_rows.csv'))
 d=d.merge(old[['i','n_box','scale']],on='i',validate='1:1')
 d['shorter']=-d.n_box
 print(tag,'scale',d.scale.dtype,'families',d.sha.nunique())
 cols='dp odds logmargin js kl tv abs_dp shorter box_real box_sum'.split()
 for lab in ['touch','cov90']:
  for name,match in [('bench_length',['bench','n_box']),('within_uid',['uid']),('within_bench',['bench'])]:
   report(tag,name,d,lab,cols,match)
  if tag=='S':report(tag,'prefix',d,lab,cols,['uid','prefix'])
  v=d.merge(d[['uid','rep','k','js','kl','tv']].assign(k=d.k+1),on=['uid','rep','k'],suffixes=('','_lag'),validate='1:1')
  report(tag,'lag_extra',v,lab,['js_lag','kl_lag','tv_lag'])
d=pd.read_csv(P/'F4.csv',float_precision='round_trip').query('mc==1').copy()
for name,match in [('within_path',['uid','rep']),('within_path_start',['uid','rep','before']),('question_depth_start',['uid','k','before'])]:
 report('mc',name,d,'rise','dp dlog trace odds logmargin margin js tv'.split(),match)
d['fall']=(d.after<d.before).astype(int)
d['move']=(d.after!=d.before).astype(int)
d['next_gain']=(d.after1>d.after).astype(int)
cols='dp odds logmargin js kl tv abs_dp'.split()
for label in ['rise','fall','move']:
 report('mc','movement',d,label,cols)
 report('mc','movement_uid_k',d,label,cols,['uid','k'])
report('mc','up_down',d[d.move==1],'rise',cols)
report('mc','lag_extra',d[d.after1.notna()],'next_gain',cols)
a=pd.DataFrame(out,columns='tag scope label signal n pos families pos_fam neg_fam pairs auc lo hi baseline diff dlo dhi valid'.split())
a.to_csv(P/'checks.csv',index=False)
print(a.pivot(index=['tag','scope','label','pairs','pos_fam'],columns='signal',values='auc').round(3).fillna('-').to_string())
