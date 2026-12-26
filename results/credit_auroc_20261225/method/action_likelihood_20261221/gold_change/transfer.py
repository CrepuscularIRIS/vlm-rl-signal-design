from compare import P, scores, evaluate, tables
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
def simple(a,b):
 return {**scores(a,b),'trace':np.log((.1-np.log(a))/(.1-np.log(b)))}
for tag in ['B','S']:
 d=pd.read_csv(P.parent/(tag+'_rows.csv'),float_precision='round_trip')
 for key,x in [('all',d),('never',d[d.never==1])]:
  evaluate(tag,key,x,simple(x.pre,x.post))
 if tag=='S':
  evaluate(tag,'old',d,simple(d.oldpre,d.oldpost))
g=P.parents[2]/'ideaspark_run/condition-continue-credit'
mc=pd.read_csv(P.parents[1]/'caption_auc_20261221/train.csv',float_precision='round_trip').query("mc==1").copy()
assert len(mc)==362 and (mc.rise==(mc.after>mc.before)).all()
obs={}
for job in json.load(open(g/'gold_visual_20261212/manifest.json')):
 if job['panel']!='train':continue
 f=g/'gold_condition_20261212/data/rows'/job['filename']
 assert hashlib.sha256(f.read_bytes()).hexdigest()==job['sha']
 q=json.load(open(f))
 if not q['options']:continue
 j=q['options'].index(q['gold'])
 for r in q['records']:
  v=np.array(r['opt'],float);p=np.exp(v-v.max());p/=p.sum()
  other=np.delete(p,j)
  obs[q['uid'],r['rep'],r['k']]=[p[j],p[j]-other.max(),v[j]-np.delete(v,j).max(),int(p[j]>other.max()),(p*np.log(p)).sum()]
a,b=(np.array([obs[r.uid,r.rep,r.k-i] for r in mc.itertuples()]) for i in [1,0])
assert np.allclose(a[:,0],mc.p_pre) and np.allclose(b[:,0],mc.p_post)
ss=simple(mc.p_pre,mc.p_post)
for j,name in enumerate(['margin','logmargin','top_change','negentropy'],1):ss[name]=b[:,j]-a[:,j]
ss.update(abs_dp=abs(mc.p_post-mc.p_pre),pre=mc.p_pre,post=mc.p_post,detail=mc.p_detail,real_vs_gray=mc.p_visual,caption_resid=mc.p_resid,dual_gray=np.minimum(mc.p_round,mc.p_visual))
mc['sha']=mc.family
mc.assign(**ss).to_csv(P/'f4_inputs.csv',index=False)
def f4(x,vals):
 from compare import tables
 ids=x.sha
 ix,fam=pd.factorize(ids);m=len(fam)
 w=np.vstack([np.ones(m),np.random.default_rng(20261221).multinomial(m,np.full(m,1/m),10000)])
 y=x.rise.values.astype(bool);p,n=ix[y],ix[~y]
 den=(w@np.bincount(p,minlength=m))*(w@np.bincount(n,minlength=m))
 from sklearn.metrics import roc_auc_score
 for name,v in vals.items():
  u=np.asarray(v)
  mat=.5+.5*np.sign(u[y,None]-u[None,~y])
  M=np.bincount((p[:,None]*m+n[None,:]).ravel(),weights=mat.ravel(),minlength=m*m).reshape(m,m)
  z=((w@M)*w).sum(1)/den
  assert abs(roc_auc_score(y,u)-z[0])<1e-12
  if name=='dp':base=z
  diff=z-base
  tables.append(['F4','all','rise',name,len(x),sum(y),m,z[0],*np.quantile(z[1:],[.025,.975]),diff[0],*np.quantile(diff[1:],[.025,.975]),len(w)-1])
f4(mc,ss)
out=pd.DataFrame(tables,columns='panel scope label score n pos families auc lo hi diff dlo dhi valid'.split())
out.to_csv(P/'transfer.csv',index=False)
print(out.query("panel=='F4' or score=='trace' and label in ['touch','cov90']").round(3).to_string(index=False))
