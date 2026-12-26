from common import *
import pandas as pd,numpy as np
def overlap(b,r):
 return max(0,min(b[2],r[2])-max(b[0],r[0]))*max(0,min(b[3],r[3])-max(b[1],r[1]))
def area(r):return (r[2]-r[0])*(r[3]-r[1])
def geom(r):
 rr=r['refs'];prev,b=r['boxes'][-2:]
 assert not any(overlap(prev,g) for g in rr)
 center=lambda b: (np.array(b[:2])+b[2:])*.5
 shifted=prev+np.tile(center(b)-center(prev),2)
 def cov(b):return max(overlap(b,g)/area(g) for g in rr)
 assert r['case']['choices']
 bs=r['boxes'];hit=cov(b)>0
 return dict(bench=r['case']['benchmark'],sha=r['sha'],prefix=r['prefix'],touch=int(hit),shift=int(cov(shifted)>0),cov90=int(cov(b)>=.9),y=r['y'],never=int(not any(cov(h)>0 for h in bs[:-1])),scale=np.log(area(b)/area(prev)),kind=re.search(r'\|\s*(\w+)',r['action'])[1],max_cov=cov(b),ntarget=len(rr))
def table(tag):
 panel={r['i']:r for r in map(json.loads,gzip.open(tag+'.jsonl.gz'))}
 a=[]
 from itertools import chain
 files=[tag+'.jsonl']+(['B.first.jsonl','B.last.jsonl'] if tag=='B' else [])
 for row in chain.from_iterable(map(json.loads,open(f)) for f in files):
  r=panel[row['i']]
  assert all(row[k]==r[k] for k in ['uid','k']) and row['mc']==1
  a.append(dict(**{k:v for k,v in row.items() if k not in ['cpu','costs']},**geom(r),rep=r['rep'],**{'sec_'+k:v for k,v in row['costs'].items()},blur_resize_sec=row['cpu'][1]))
 d=pd.DataFrame(a).sort_values('i')
 assert d.i.is_unique and len(d)==len(panel)
 d['delta']=d.post-d.pre
 for c in ['cap','box','full']:d['abs_'+c]=d[c].abs()
 if tag=='S':
  old=pd.read_csv(ROOT/'method/plan_bbox_20261221/comparison/direction_rows.csv')
  assert (old['loc'].ne('miss').values==d.touch.values).all() and (old.shift_touch.values==d['shift'].values).all()
  d=d.merge(old[['uid','k','rep','raw','neutral']],validate='1:1')
  g=pd.read_csv(G/'trajectory.csv.gz')
  init=pd.read_csv(G/'D0_raw.csv').set_index('uid').G0_body
  g=g.sort_values(['uid','rep','k'])
  g['previous']=g.groupby(['uid','rep']).rawG0_body.shift().fillna(g.uid.map(init))
  g['oldpre']=g.groupby(['uid','rep']).rawG0_body.shift()
  g['earlier']=g.groupby(['uid','rep']).previous.shift()
  g['oldpost']=g.rawG0_body
  d=d.merge(g[['uid','rep','k','oldpre','earlier','oldpost']],validate='1:1')
  d['prior_delta']=d.oldpre-d.earlier
  assert np.allclose(d.raw,d.oldpost-d.oldpre)
  for pre,orig in [('pre','oldpre'),('post','oldpost'),('delta','raw')]:
   print(pre,'replay abs diff',(d[pre]-d[orig]).abs().quantile([.5,.9,.99,1]).round(5).values,'spearman',d[pre].rank().corr(d[orig].rank()))
 assert not d.isna().any().any()
 d.to_csv(tag+'_rows.csv',index=False)
 print(tag,len(d),d.sha.nunique(),d.never.sum(),d.touch.sum(),d['shift'].sum(),d.cov90.sum(),d.y.sum())
 print('median |D|',d[['abs_cap','abs_box','abs_full']].median().round(5).to_dict())
 print('token means',d[['n','npost','n_cap','n_box','n_full']].mean().round(2).to_dict())
 return d
def run(tag,d):
 gold='raw' if tag=='S' else 'delta'
 scores=['cap','box','full',gold,'pre','post','eos','abs_cap','abs_box','abs_full','cap_real','box_real','full_real','scale','n_cap','k']+(['neutral','delta','prior_delta'] if tag=='S' else [])
 out=[]
 def evaluate(group,x,label,within=False):
  y=x[label].values.astype(bool)
  if not y.any() or y.all():return
  ix,fam=pd.factorize(x.sha);m=len(fam)
  p,n=ix[y],ix[~y]
  if within:
   mask=x.prefix.values[y,None]==x.prefix.values[None,~y]
   if not mask.sum():return
   pairs=int(mask.sum())
   count=np.bincount(p,weights=mask.sum(1),minlength=m)
   effect=int((count>0).sum())
  else:
   pairs=len(p)*len(n);effect=m
  w=np.vstack([np.ones(m),np.random.default_rng(20261221).multinomial(m,np.full(m,1/m),10000)])
  if within:den=w@count
  else:den=(w@np.bincount(p,minlength=m))*(w@np.bincount(n,minlength=m))
  def auc(s):
   v=x[s].values
   mat=.5+.5*np.sign(v[y,None]-v[None,~y])
   if within:num=w@np.bincount(p,weights=(mask*mat).sum(1),minlength=m)
   else:
    a=np.bincount((p[:,None]*m+n[None,:]).ravel(),weights=mat.ravel(),minlength=m*m).reshape(m,m)
    num=((w@a)*w).sum(1)
   return np.divide(num,den,out=np.full(w.shape[0],np.nan),where=den>0)
  base=auc(gold)
  def ci(x):return [x[0],*np.nanquantile(x[1:],[.025,.975])]
  for s in scores:
   z=auc(s)
   out.append([tag,group,label,s,len(x),int(sum(y)),m,effect,pairs,*ci(z),*ci(z-base),int((den[1:]>0).sum())])
 for label in ['touch','shift','cov90','y']:
  evaluate('all',d,label)
  evaluate('never',d[d.never==1],label)
  evaluate('touched_before',d[d.never==0],label)
  if tag=='S':evaluate('same_prefix',d,label,True)
  if tag=='B':
   seen=set(r['sha'] for r in map(json.loads,gzip.open('S.jsonl.gz')))
   evaluate('no_overlap_S',d[~d.sha.isin(seen)],label)
 for name,x in [('k2',d[d.k==2]),('k3_5',d[d.k.between(3,5)]),('k6_11',d[d.k>=6]),('single',d[d.ntarget==1]),*list(d.groupby('bench'))]:
  for label in ['touch','shift']:evaluate(name,x,label)
 df=pd.DataFrame(out,columns='tag group label score n pos families effective pairs auc lo hi delta_vs_gold dlo dhi valid'.split())
 df.to_csv(tag+'_auc.csv',index=False)
 print(df.query("group=='all' and label=='touch'")[['score','auc','lo','hi','delta_vs_gold','dlo','dhi']].round(3).to_string(index=False))
def timing(tag,d):
 d['sec_pair']=d.sec_real+d.sec_blur
 a=d[['sec_pre','sec_post','sec_real','sec_blur','sec_pair','blur_resize_sec']]*1000
 stats=a.describe(percentiles=[.25,.5,.75,.95]).T
 stats['sum_sec']=a.sum()/1000
 stats['vs_pre']=a.sum()/a.sec_pre.sum()
 stats.to_csv(tag+'_timing.csv')
 print(stats[['mean','25%','50%','75%','sum_sec','vs_pre']].round(3).to_string())
if __name__=='__main__':
 for tag in sys.argv[1:] or ['S','B']:
  d=table(tag);run(tag,d);timing(tag,d)
