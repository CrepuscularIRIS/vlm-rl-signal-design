import pandas as pd
x=pd.read_csv('trajectories.csv',low_memory=False)
def ratio(a,b):return f'{a}/{b} ({100*a/b:.2f}%)'
for m,t in x.groupby('arm'):
 print(m,'wrong',t.wrong.sum(),'dual',ratio(t.dual.sum(),t.wrong.sum()),'post',ratio(t.post.sum(),t.multiwrong.sum()),'screen among valid',ratio(t.flag.sum(),t.validwrong.sum()),'neg',ratio(t.miss.sum(),t.negchecked.sum()),'1st',t[(t.crops==1)&(t.dual==1)].shape[0])
print(pd.crosstab(x[x.wrong==1].primary,x[x.wrong==1].arm,margins=True))
print(x[x.all3multi==1].groupby('arm')[['post','dual','other','counter']].sum())
print('total',x[['dual','post','other','counter','flag','negchecked','miss']].sum())
print(pd.read_csv('family_intervals.csv').query('metric.str.contains("SG51minusB51|same_panel")',engine='python').round(4))
print(pd.crosstab(x[(x.wrong==1)&(x.crops==1)&(x.end=='answer')].primary,x[(x.wrong==1)&(x.crops==1)&(x.end=='answer')].arm))
print(x[x.uid.isin(['mme_lite:10605','o3bench:138','o3bench:283'])][['uid','arm','primary','dual','second','screen','other','counter']])
