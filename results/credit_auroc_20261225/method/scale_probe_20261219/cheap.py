from common import *
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
a=pd.read_csv('../gold_paths_20261219/B16.csv.gz')
rows=[]
for t in a.itertuples():
 r=[getattr(t,'r'+str(i)) for i in range(t.n+1)]
 m=[getattr(t,'m'+str(i)) for i in range(t.n+1)]
 for j in range(1,t.n+1):
  rows.append([t.kind,t.uid,t.rep,t.family,int(t.family,16)%5,j,r[0],r[j],r[j-1],max(r[:j]),m[j],m[j-1],t.tau])
d=pd.DataFrame(rows,columns='kind uid rep family fold k R G prev peak N Nprev tau'.split())
out=[];weights=[]
def fit(tr,te,f):
 w=1/tr.groupby('family').G.transform('size').values
 x=tr[f].values;mu=np.average(x,0,weights=w);sd=np.sqrt(np.average((x-mu)**2,0,weights=w));sd[sd<1e-8]=1.
 m=Ridge(alpha=1).fit((x-mu)/sd,tr.N.values,sample_weight=w)
 weights.append([typ,int(te.fold.iloc[0]),model,m.intercept_-(mu/sd)@m.coef_,*m.coef_/sd])
 return m.predict((te[f].values-mu)/sd)
for typ,t in d.groupby('kind'):
 x=t.copy();x['raw']=x.G;x['half']=(x.R+x.G)/2;x['root']=x.R
 for f in range(5):
  train=x[x.fold!=f];test=x[x.fold==f];assert not set(train.uid)&set(test.uid)
  for model,feats in [('rootfit',['R','G']),('current',['G']),('two',['R','G']),('four',['R','G','prev','peak'])]:
   tr=train.query('k==1').drop_duplicates('uid') if model=='rootfit' else train.query('k>1')
   x.loc[test.index,model]=fit(tr,test,feats)
 for name in ['raw','root','half','rootfit','current','two','four']:
  x['prev_hat']=x.groupby(['uid','rep'])[name].shift(1)
  w=x[x.k>1].copy();assert w.prev_hat.notna().all()
  sign=lambda d:np.sign(d)* (abs(d)>w.tau)
  truth=sign(w.N-w.Nprev);pred=sign(w[name]-w.prev_hat)
  w['sq']=(w.N-w[name])**2;w['loss0']=(w.N-w.G)**2;w['better']=w.loss0-w.sq
  w['right']=1.*(truth==pred);w['opposite']=1.*(truth*pred<0)
  w['gap']=w.N-w.G;w['estimated']=w[name]-w.G
  w['large']=w.gap>.1;w['hit']=w.large&(w.estimated>.1);w['marked']=w.estimated>.1
  for key,h in [('all',w),('2',w[w.k==2]),('3+',w[w.k>2])]:
   r=h.groupby(['family','k'])[['sq','better','right','opposite']].mean().groupby(level=0).mean()
   ci=np.quantile(r.better.values[rng.integers(len(r),size=(3000,len(r)))].mean(1),[.025,.975])
   out.append([typ,key,name,len(h),len(r),r.sq.mean(),r.better.mean(),*ci,r.right.mean(),r.opposite.mean(),h.large.sum(),h.marked.sum(),h.hit.sum()])
 d.loc[x.index,['raw','root','half','rootfit','current','two','four']]=x[['raw','root','half','rootfit','current','two','four']]
pd.DataFrame(weights,columns='kind fold model intercept first second third fourth'.split()).to_csv('weights.csv',index=False)
d.to_csv('cheap_predictions.csv.gz',index=False)
s=pd.DataFrame(out,columns='kind scope features events families mse gain low high same opposite large predicted hit'.split());s.to_csv('cheap.csv',index=False);print(s.query("scope=='all'").round(5).to_string(index=False))
