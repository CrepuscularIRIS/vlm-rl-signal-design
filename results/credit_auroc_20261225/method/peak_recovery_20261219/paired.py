import pandas as pd, numpy as np
rng=np.random.default_rng(20261219)
d=pd.read_csv('behavior.csv')
r=[]
for sample,df in [('all',d),('common',d[d.common])]:
 p=df.groupby(['uid','model','state']).y.mean().unstack([1,2])
 for api in ['GLM-5.4','DeepSeek-v4.1-flash']:
  for ctrl in ['SFT','GRPO']:
   for s in ['B','M','T']:
    gap=p[api,s]-p[ctrl,s]
    diff=gap-(p[api,'C']-p[ctrl,'C'])
    for tag,x in [('raw',gap),('vsC',diff)]:
     a=x.values;lo,hi=np.quantile(a[rng.integers(len(a),size=(20000,len(a)))].mean(1),[.025,.975])
     r.append([sample,api,ctrl,s,tag,len(a),a.mean(),lo,hi,(a>0).sum(),(a==0).sum(),(a<0).sum()])
z=pd.DataFrame(r,columns='sample api ctrl state comparison families mean lo hi win tie loss'.split())
z.to_csv('paired.csv',index=False)
print(z.query('state=="M" and sample=="all"').round(4).to_string(index=False))
