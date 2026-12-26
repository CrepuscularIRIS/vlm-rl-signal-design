from dataset import *
h=pd.read_csv('trajectory_latest.csv.gz',float_precision='round_trip')
for name in ('raw','neutral'):
 v=h[name+'G0_body']
 h[name+'_old']=v-h.groupby(['uid','rep'])[name+'G0_body'].shift()
init=pd.read_csv(C/'commit_retest_20261215/D0_raw.csv').set_index('uid').G0_body
h['prior_delta']=h.groupby(['uid','rep']).raw_old.shift().fillna(h.groupby(['uid','rep']).rawG0_body.shift()-h.uid.map(init))
for file in ['S.csv','S_rows.csv']:
 d=pd.read_csv(file,float_precision='round_trip')
 names=['raw_old','neutral_old','prior_delta']
 d=d.drop(columns=names,errors='ignore').merge(h[['uid','k','rep']+names],on=['uid','rep','k'],validate='1:1')
 assert len(d)==206 and d[names].notna().all().all()
 d.to_csv(file,index=False)
