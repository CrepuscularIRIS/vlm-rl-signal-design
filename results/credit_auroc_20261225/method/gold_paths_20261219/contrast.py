from joint import *
from sklearn.metrics import roc_auc_score
a['prevhigh']=a.prev>.1
a['endhigh']=a.gap>.1
a['change']=a.Fdelta.gt(0)
a['harm']=a.Fdelta.lt(0)
a['up']=a.Fdelta*4
print('combined');print(a.groupby(['prevhigh','endhigh']).agg(paths=('uid','size'),uids=('uid','nunique'),better=('change','sum'),worse=('harm','sum'),delta=('up','sum')))
print(a.groupby('arm').agg(count=('uid','size'),rhigh=('rpeak',lambda x:(x>=.7).sum()),mhigh=('mpeak',lambda x:(x>=.7).sum()),rhfinal=('rlast',lambda x:(x>=.7).sum()),mhfinal=('mlast',lambda x:(x>=.7).sum()),delta=('up','sum')))
print('both',pd.crosstab(a.rpeak>=.7,a.mpeak>=.7))
# Stratified paired bootstrap, outcomes held fixed by history
def auc(x,y):
 x=x[ids];y=y[ids];pos=y.sum(1);neg=y.shape[1]-pos
 return ((rankdata(x,axis=1)*y).sum(1)-pos*(pos+1)/2)/np.where(pos*neg==0,np.nan,pos*neg)
def score(f):
 x=a[f].values;y=a.Fdelta.values
 return np.array([rho(x,y),roc_auc_score(y>0,x)]),np.array([rho(x[ids],y[ids]),auc(x,y>0)])
tbl=[]
for f in ['gap','prev','mprev','rprev','mlast','previous_max','prev-gap','prev-mprev','gap-mlast']:
 v,bb=score(f.split('-')[0])
 if '-' in f:
  w,ww=score(f.split('-')[1]);v-=w;bb-=ww
 for key,val,bs in zip(['rho','auc'],v,bb):
  tbl.append([f,key,val,*np.nanquantile(bs,[.025,.975])])
tt=pd.DataFrame(tbl,columns=['key','metric','value','lo','hi']);tt.to_csv('contrasts.csv',index=False)
print(tt.round(3).to_string(index=False))
for x in [a,a[~a.uid.isin(['o3bench:91','o3bench:95'])]]:
 print(len(x),[(key,round(rho(x[key].values,x.Fdelta.values),3)) for key in ['gap','prev','mprev']])
for h in [.05,.10,.20]:
 print('threshold',h)
 for col in ['gap','prev']:
  x=a[a[col]>h];print(col,len(x),x.uid.nunique(),x.change.sum(),x.harm.sum())
 z=s[s.k>=1].copy();z['opposite']=(z.raw_step< -h)&(z.neutral_step>h);z['updown']=(z.raw_step>h)&(z.neutral_step< -h);z['bothdown']=(z.raw_step< -h)&(z.neutral_step< -h)
 print(z[['opposite','updown','bothdown']].sum().to_dict(),z.groupby(['arm','uid'])[['opposite','updown','bothdown']].max().sum().to_dict())
 print('raw drop',len(z[z.raw_step< -h]))
print('example')
for x in map(json.loads,open('../premise_audit_20261219/probe/receipt/SG51_results.jsonl')):
 if x['uid']=='treebench:138' and x['variant']=='neutral':print(x['text'])
