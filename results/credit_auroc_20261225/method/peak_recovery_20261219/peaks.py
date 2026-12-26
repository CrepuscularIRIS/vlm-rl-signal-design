from pathlib import Path
import pandas as pd, numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor as Tree
P=Path('../gold_paths_20261219')
rng=np.random.default_rng(20261219)
def ci(x):
 x=np.asarray(x)
 if not len(x):return [None]*3
 res=np.array([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(50)]).flatten()
 return [x.mean(),*np.quantile(res,[.025,.975])]
def status(d):
 d['rise']=d.post-d.pre>d.tau
 d['below']=d.peak-d.pre>d.tau
 d['rebound']=d.rise&d.below
 d['breakout']=d.post>d.peak+d.tau
 d['sub']=d.rebound&~d.breakout
 d['strict_sub']=d.rebound&(d.post<d.peak-d.tau)
 d['crop_peak']=d.peak>d.root+d.tau
 d['unique']=d.below&d.crop_peak
 d['reb_unique']=d.unique&d.rise
 d['sub_unique']=d.reb_unique&~d.breakout
 d['low']=d.peak<.7
 d['missed']=d.low&d.rise
 d['recover']=d.rebound&(d.peak>=.7)
 return d
def convert(x,p):
 out=[]
 for k in range(1,6):
  z=x[x.n>=k].copy()
  take=z[['uid','rep','family','kind','step','n','y','tau','wins']].copy()
  take['path']=z.index
  take['root']=z[p+'0'];take['pre']=z[p+str(k-1)];take['post']=z[p+str(k)]
  take['peak']=z[[p+str(j) for j in range(k)]].max(axis=1)
  take['k']=k
  out.append(take)
 t=pd.concat(out,ignore_index=True)
 assert len(t)==x.n.sum() and not t.isnull().any().any()
 return status(t)
def supply(label,t):
 for typ,d in t.groupby('kind'):
  for name,q in [('all',d),('after1',d[d.k>1]),('rise',d[d.rise]),('below',d[d.below]),('rebound',d[d.rebound]),('sub',d[d['sub']]),('strict_sub',d[d.strict_sub]),('reb_unique',d[d.reb_unique]),('sub_unique',d[d.sub_unique]),('missed',d[d.missed]),('recover',d[d.recover])]:
   m=q[q.wins.between(1,7)]
   supply_rows.append(dict(panel=label,kind=typ,event=name,calls=len(q),paths=q.path.nunique(),families=q.family.nunique(),uids=q.uid.nunique(),wrong=q[q.y==0].path.nunique(),mixedwrong=m[m.y==0].path.nunique(),mixedright=m[m.y==1].path.nunique(),mean_per_step=len(q)/d.step.nunique()))
  if typ!='G2':continue
  for threshold in [.5,.7,.9]:
   # Mark the first post-crop drawdown with budget left, regardless of the next action.
   d=d.sort_values(['path','k'])
   for start in ['original','crop']:
    z=d.copy()
    if start=='crop':z['peak']=z.groupby('path').post.transform(lambda v:v.cummax().shift(1))
    a=z[(z.k<5)&(z.peak>=threshold)&(z.post<threshold-z.tau)].drop_duplicates('path')
    further=d[['path','k','post']].merge(a[['path','k']],on='path',suffixes=('','0'))
    a=a.copy()
    a['nextpeak']=a.path.map(further[further.k>further.k0].groupby('path').post.max())
    c=a[a.n>a.k];w=c[c.y==1]
    assert c.nextpeak.notna().all()
    falls.append(dict(panel=label,start=start,threshold=threshold,total=d.path.nunique(),multi=d[d.k>=2].path.nunique(),paths=len(a),family=a.family.nunique(),stop=len(a)-len(c),stopright=int(a.y.sum()-c.y.sum()),continued=len(c),right=len(w),back=int((c.nextpeak>=threshold).sum()),back_right=int((w.nextpeak>=threshold).sum()),below_right=int((w.nextpeak<threshold).sum())))
def unique_check(t):
 # earliest crop whose peak adds information beyond starting, previous and current score
 z=t[(t.k>=3)&(t.k<5)].copy()
 z['last']=z.path.map(t[t.k==1].set_index('path').post) # overwritten for k4
 for j in [3,4]:
  m=z.k==j;z.loc[m,'last']=z.loc[m,'path'].map(t[t.k==j-1].set_index('path').post)
 z['older']=z.peak-z[['root','pre','post']].max(axis=1)>z.tau
 # Family held out, only history known at the end of k. Count a stop as no more crops.
 z['newcorrect']=z.y*(z.n>z.k)
 z['left']=z.n-z.k
 z['lastdiff']=z.post-z.pre
 z['dd']=np.maximum(0,z.peak-z.post)
 z['extra']=np.maximum(0,z.peak-z[['root','pre','post']].max(axis=1))
 print('SG G2 k=3/4 states',len(z),'older',sum(z.older),'paths',z[z.older].path.nunique())
 z=z.reset_index(drop=True)
 base=['root','pre','post','k','step','lastdiff']
 src=pd.get_dummies(z.uid.str.split(':').str[1],dtype=float)
 for target in ['y','newcorrect','left']:
  for tag,cols in [('base',base),('plus',base+['peak','dd','extra'])]:
   X=pd.concat([z[cols],src],axis=1).to_numpy()
   pred=np.zeros(len(z))
   for i,j in GroupKFold(5).split(X,groups=z.family):
    model=Tree(max_iter=65,learning_rate=.08,max_leaf_nodes=9,l2_regularization=1,min_samples_leaf=55,early_stopping=False,random_state=3)
    pred[j]=model.fit(X[i],z[target].values[i]).predict(X[j])
   z[tag]=(z[target]-pred)**2
  for key,q in [('all',z),('older',z[z.older])]:
   f=q.groupby('family')[['base','plus']].mean()
   test.append([target,key,len(q),len(f),*f.mean().values,*ci(f.base-f.plus)])
supply_rows=[];falls=[];test=[]
for file in ['SG','B16']:
 x=pd.read_csv(P/(file+'.csv.gz'))
 orig=convert(x,'r')
 supply(file+'-raw',orig)
 if file=='SG':
  unique_check(orig[orig.kind=='G2'])
  orig[orig.rebound].to_csv('sg_rebounds.csv.gz',index=False)
 else:
  neu=convert(x,'m')
  supply(file+'-neutral',neu)
  print('B16 both',pd.crosstab([orig.kind,orig.rebound],neu.rebound))
  print('B16 strict',pd.crosstab([orig.kind,orig.sub_unique],neu.sub_unique))
  pd.concat([orig,neu[['pre','post','peak','rebound','sub_unique']].add_prefix('neutral_')],axis=1).to_csv('b16_cut_pair.csv.gz',index=False)
pd.DataFrame(supply_rows).to_csv('supply.csv',index=False)
pd.DataFrame(falls).to_csv('fall.csv',index=False)
pd.DataFrame(test,columns='target slice n families baseline withPeak gain lo hi'.split()).to_csv('future.csv',index=False)
# Pre/post log-likelihood, independent F4, no G2 threshold transfer.
v=pd.read_csv('../scale_probe_20261219/align_events.csv').sort_values(['uid','rep','k'])
assert len(v)==948 and v.family.nunique()==71
v['root']=np.exp(v.origin)
v['pre']=np.exp(v.pre);v['post']=np.exp(v.post)
v['peak']=np.maximum(v.root,v.groupby(['uid','rep']).pre.cummax())
v['change']=(v.after-v.before)/4
assert np.allclose(v.change,v.delta)
r=[]
for tol in [0,.01,.05]:
 v['tau']=tol
 v=status(v)
 for name,m in [('rise',v.rise),('rebound',v.rebound),('sub',v['sub']),('strict_sub',v.strict_sub),('breakout',v.breakout),('reb_unique',v.reb_unique),('sub_unique',v.sub_unique),('decline',v.pre-v.post>tol)]:
  q=v[m];f=q.groupby('family').change.mean()
  r.append([tol,name,len(q),q.groupby(['uid','rep']).ngroups,len(f),sum(q.change>0),sum(q.change==0),sum(q.change<0),*ci(f)])
 v.to_csv('f4_'+str(tol)+'.csv',index=False)
pd.DataFrame(r,columns='tau what calls paths families better same worse delta lo hi'.split()).to_csv('f4.csv',index=False)
