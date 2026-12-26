"""Retrospective estimates only, no new labels or model calls."""
import numpy as np,pandas as pd,json
from pathlib import Path
from itertools import combinations,product
L=Path(__file__).resolve().parent
M=L.parents[1]
D=M.parent/'ideaspark_run/condition-continue-credit'
Q=L.parent/'locate_metrics/local_q4'
out=[]
def report(tag,f,cs):
 x=f.groupby('family')[cs].mean()
 w=np.random.default_rng(20261221).multinomial(len(x),np.ones(len(x))/len(x),size=10000)
 r=w@x.to_numpy()/len(x)
 for j,c in enumerate(cs):
  out.append([tag,len(f),len(x),c,x[c].mean(),*np.quantile(r[:,j],[.025,.975])])
# Enumerate all splits, with ties giving equal weight to both candidates.
def cv(a,b):
 def splits(q):
  n=round(4*q);assert n/4==q
  return [(i/2,(n-i)/2) for p in combinations(range(4),2) for i in [sum(j<n for j in p)]]
 return np.mean([((u+v)+np.sign(x-y)*(u-v))/2 for (x,u),(y,v) in product(splits(a),splits(b))])
pairs=pd.read_csv(Q/'pairs.csv')
fam=pd.read_csv(Q/'families.csv')
assert len(pairs)==303 and fam.sha.nunique()==len(fam)==37
p=pairs.merge(fam[['uid','sha','Q0']],on='uid',validate='m:1').rename(columns={'sha':'family'})
reader=pd.read_csv(Q/'reader.csv').query("cond=='real'").set_index(['uid','mode','name'])
for col,kind in [('', 'uniform'),('_orig','orig')]:
 a,b,real,rand=[p[k+col] for k in ('QA','QB','VR','random')]
 for name,rate in [('a',a),('b',b)]:
  assert all(reader.loc[u,kind,c].rate==v for u,c,v in zip(p.uid,p[name],rate))
 assert np.allclose(real,p.pR*a+(1-p.pR)*b) and np.allclose(rand,(a+b)/2)
 p['real']=real;p['random_rate']=rand;p['apparent']=np.maximum(a,b)
 p['split']=[cv(x,y) for x,y in zip(a,b)]
 p['apparent_gain']=p.apparent-real;p['split_gain']=p.split-real
 p['split_vs_rand']=p.split-rand;p['real_vs_rand']=real-rand
 p['real_vs_lowres']=p['L'+col];p['real_vs_stop']=real-p.Q0
 p['non_tie']=(a!=b).astype(int)
 assert np.allclose(p.real_vs_lowres,(p.pR-p.pC)*(a-b))
 assert np.allclose(p.groupby('uid').real.mean(),fam.set_index('uid').sort_index()['VR'+col])
 report(kind,p,['real','random_rate','apparent','split','apparent_gain','split_gain','split_vs_rand','real_vs_rand','real_vs_lowres','real_vs_stop'])
 p.groupby('uid')[['real','random_rate','apparent','split','split_gain','non_tie']].mean().to_csv(L/f'{kind}.csv')
 print(kind,(a!=b).sum(),p.groupby('uid').non_tie.sum().gt(0).sum(),p.groupby('uid').split_gain.mean().round(7).apply(np.sign).value_counts().to_dict())
# Probability readout for MC only. Pre/post counts from independent readbacks (4 each).
e=pd.read_csv(M/'scale_probe_20261219/align_events.csv').sort_values(['uid','rep','k']).copy()
q={x['uid']:x for x in (json.loads(f.read_bytes()) for f in (D/'gold_condition_20261212/data/rows').glob('*.json'))}
assert len(e)==948 and e.family.nunique()==len(q)==71
assert not e.duplicated(['uid','rep','k']).any()
for item in q.values():item['idx']={(r['rep'],r['k']):r for r in item['records']}
def prob(z,k):
 u=q[z.uid];a=u['idx'][z.rep,k]
 assert u['sha']==z.family and a['Y']==z.Y
 if not u['options']:return np.nan
 v=np.array(a['opt']);v=np.exp(v-v.max())
 return v[u['options'].index(u['gold'])]/v.sum()
e['P0']=[prob(z,z.k-1) for z in e.itertuples()]
e['P1']=[prob(z,z.k) for z in e.itertuples()]
check=pd.read_csv(M/'caption_auc_20261221/train.csv').query('mc==1')
x=e.merge(check,on=['uid','rep','k'],validate='1:1')
assert len(x)==362 and np.allclose(x.P0,x.p_pre) and np.allclose(x.P1,x.p_post)
for k in ['before','after']:assert (x[k+'_x']==x[k+'_y']).all()
g=e.groupby(['uid','rep'])
for k in ['P1','before','after','k','family','P0']:e['next_'+k]=g[k].shift(-1)
z=e[e.next_k.notna()&e.P0.notna()].copy()
assert (z.next_k==z.k+1).all() and (z.family==z.next_family).all() and np.allclose(z.P1,z.next_P0)
tau=.06209738914294238
z['flat']=(z.P1-z.P0).abs()<=tau
z['trigger']=z.flat&(z.next_P1-z[['P0','P1']].max(axis=1)>tau)
z['immediate']=(z.after-z.before)/4
z['later']=(z.next_after-z.next_before)/4
z['net2']=(z.next_after-z.before)/4
z['plus']=(z.later>0).astype(int);z['minus']=(z.later<0).astype(int)
z['netpos']=(z.net2>0).astype(int)
z['contribution']=z.trigger*z.later
z['same_state']=(z.next_before-z.after)/4
z=z.merge(e[['uid','rep','k','drop']].rename(columns={'k':'next_k','drop':'rear_filter'}),on=['uid','rep','next_k'],validate='1:1')
assert len(z)==541
print(z[z.trigger].rear_filter.fillna('eligible').value_counts())
z.to_csv(L/'windows.csv',index=False)
for key,r in [('all_mc',z),('flat_mc',z[z.flat]),('flagged',z[z.trigger]),('other_flat',z[z.flat&~z.trigger])]:
 print(key,len(r),r.family.nunique(),r.groupby(['uid','rep']).ngroups,r.source.value_counts().to_dict(),r.later.apply(np.sign).value_counts().to_dict(),r.net2.apply(np.sign).value_counts().to_dict())
 report(key,r,['trigger','immediate','later','net2','plus','minus','netpos','contribution','same_state'])
t=pd.DataFrame(out,columns='panel count families metric mean lo hi'.split())
t.to_csv(L/'results.csv',index=False)
print(t.round(4).to_string(index=False))
# Population check and placebo: assign as many flags to flat-first windows within each family.
f=z[z.flat].copy()
f['random_contribution']=f.later*f.groupby('family').trigger.transform('mean')
f['versus_random']=f.contribution-f.random_contribution
report('flat_same_supply',f,['contribution','random_contribution','versus_random'])
# Next caption at actual old prompt with inserted text vs full next receipt and two visual controls.
a=z.merge(check.rename(columns={'k':'next_k'}),on=['family','uid','rep','next_k'],validate='1:1')
assert len(a)==z.rear_filter.isna().sum()==244 and (a.before_y==a.next_before).all() and (a.after_y==a.next_after).all()
assert np.allclose(a.P1,a.p_pre) and np.allclose(a.next_P1,a.p_post) and np.allclose(a.p_text+a.p_resid,a.p_round)
b=a[a.trigger].copy()
b['caption_over_tau']=b.p_text>tau
b['caption_net']=(b.p_mid-b[['P0','P1']].max(axis=1))>tau
b['caption_share_over_half']=b.p_text>b.p_round/2
b['old_net']=(b.p_post-b.p_detail-b[['P0','P1']].max(axis=1))>tau
b['grey_net']=(b.p_post-b.p_visual-b[['P0','P1']].max(axis=1))>tau
b.to_csv(L/'visual.csv',index=False)
print(b.groupby(['caption_net','old_net']).size())
print(b[['caption_net','old_net','grey_net','caption_share_over_half']].sum())
report('visual_subset',b,['p_pre','p_mid','p_post','p_round','p_text','p_resid','p_detail','p_visual','later','caption_net','old_net','grey_net'])
print(b.groupby('source').size())
print(b.groupby('caption_net').later.agg(['size','mean']))
# Verify split enumeration against explicit 2-vs-2 labels for all possible 4-answer counts
for i,j in product(range(5),repeat=2):
 a=np.arange(4)<i;b=np.arange(4)<j
 def split(arr,k):
  mask=np.isin(np.arange(4),k);return arr[mask].mean(),arr[~mask].mean()
 vv=[]
 for s,r in product(combinations(range(4),2),repeat=2):
  x,u=split(a,s);y,v=split(b,r)
  vv.append(u if x>y else v if y>x else (u+v)/2)
 assert abs(cv(i/4,j/4)-np.mean(vv))<1.e-9
t=pd.DataFrame(out,columns='panel count families metric mean lo hi'.split())
t.to_csv(L/'results.csv',index=False)
print(t.tail(15).round(4).to_string(index=False))
