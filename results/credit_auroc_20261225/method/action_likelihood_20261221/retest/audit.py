from dataset import P
import pandas as pd, numpy as np, json,re
from sklearn.metrics import roc_auc_score
tables=[pd.read_csv(P/(n+'_auc.csv')) for n in ['B','S','F4','delay']]
tables.extend(pd.read_csv(P/(f+'.csv')) for f in ['contrasts','checks'])
res=pd.concat(tables,ignore_index=True)
assert not res.duplicated(['tag','scope','label','signal']).any()
assert np.isfinite(res[['auc','lo','hi','diff','dlo','dhi']]).all().all()
res.to_csv(P/'all_auc.csv',index=False)
print('AUC rows',list(map(len,tables)),len(res),'min valid',res.valid.min())
def get(tag,scope,label,key):
 a=res.query('tag==@tag and scope==@scope and label==@label and signal==@key')
 assert len(a)==1
 return a.iloc[0].auc
for t in 'BS':
 d=pd.read_csv(P/(t+'.csv'))
 old=pd.read_csv(P.parent/(t+'_auc.csv'))
 names={'delta':'dp','box':'box','cap':'cap','full':'full','pre':'pre','post':'post','eos':'eos','raw':'raw_old','neutral':'neutral_old','box_real':'box_real','abs_cap':'abs_cap','abs_box':'abs_box','abs_full':'abs_full','full_real':'full_real','cap_real':'cap_real'}
 diffs=[]
 for r in old.query('group=="all"').itertuples():
  if r.score in names: diffs.append(abs(get(t,'all',r.label,names[r.score])-r.auc))
 print(t,'legacy AUC max change',max(diffs),'comparisons',len(diffs))
 assert max(diffs)<1e-5
 print(t,'sign',pd.crosstab(d.dp>0,d.cov90))
 assert np.array_equal(np.sign(d.dp),np.sign(d.dlog)) and np.array_equal(np.sign(d.dp),np.sign(d.trace)) and np.array_equal(np.sign(d.dp),np.sign(d.odds))
 print(t,'margin opposite signs',sum(d.dp*d.margin<0))
 for sc in ('all','never','matched_question','prior_changes'):
  z=res.query('tag==@t and scope==@sc and label=="cov90"')
  print(sc,z.set_index('signal').auc.round(3).to_dict())
old=pd.read_csv(P.parent/'gold_change/transfer.csv').query('panel=="F4"')
diffs=[]
for r in old.itertuples():
 key={'dlogit':'odds','top_change':'top','negentropy':'negH','real_vs_gray':'gray','caption_resid':'p_resid','brier':'binary_brier'}.get(r.score,r.score)
 diffs.append(abs(get('mc','old_screen','rise',key)-r.auc))
print('F4 matched old',len(diffs),max(diffs))
assert max(diffs)<1e-5
jobs=[]
for id in (0,1):
 text=(P/f'gpu{id}.log').read_text()
 start=int(re.search(r'START \d (\d+)',text)[1]);end=int(re.search(r'EXIT 0 (\d+)',text)[1])
 peak=max(int(a) for a in re.findall(r'DONE \S+ \d+ [\d.]+ (\d+)',text))
 jobs.append(dict(gpu=id,start=start,end=end,seconds=end-start,peak_MiB=peak))
hours=sum(j['seconds'] for j in jobs)/3600
assert hours<1
receipt=dict(jobs=jobs,gpu_hours=hours,states={},uses=1178,warm_repeats=3)
for tag in ['B0','B1','S1']:
 a=list(map(json.loads,open(P/(tag+'.jsonl'))))
 receipt['states'][tag]=dict(n=len(a),max_diff=max(r['error'] for r in a),mean_sec=np.mean([r['sec'] for r in a]))
(P/'usage.json').write_text(json.dumps(receipt,indent=2))
print(receipt)
