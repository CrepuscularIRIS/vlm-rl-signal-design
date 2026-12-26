from dataset import P
import sys,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from functools import lru_cache
@lru_cache(maxsize=4)
def weights(m):
 return np.vstack([np.ones(m),np.random.default_rng(20261221).multinomial(m,np.full(m,1/m),10000)])
out=[]
def report(tag,scope,d,label,cols,match=None):
 y=d[label].to_numpy().astype(bool)
 if not 0<sum(y)<len(d):return
 ix,unique=pd.factorize(d.sha,sort=True);m=len(unique)
 p=ix[y];n=ix[~y]
 w=weights(m)
 keys=(p[:,None]*m+n[None,:]).ravel()
 if match is None:mask=np.ones((len(p),len(n)),bool)
 else:
  mask=np.ones((len(p),len(n)),bool)
  for col in match:
   vals=d[col].values;mask&=vals[y,None]==vals[None,~y]
 if not mask.any():return
 def agg(v):
  M=np.bincount(keys,weights=(mask*v).ravel(),minlength=m*m).reshape(m,m)
  # Treat pairs belonging to the same sampled cluster as a single block for matched same-question comparisons.
  if match and 'uid' in match:
   assert M.sum()==np.trace(M)
   return w@np.diag(M)
  return ((w@M)*w).sum(1)
 den=agg(1)
 assert den[0]==mask.sum()
 fam_pos=len(np.unique(p[mask.any(1)]));fam_neg=len(np.unique(n[mask.any(0)]))
 for i,k in enumerate(cols):
  s=d[k].values
  assert np.isfinite(s).all(), (tag,scope,k)
  mat=.5+.5*np.sign(s[y,None]-s[None,~y])
  a=np.divide(agg(mat),den,out=np.full(len(w),np.nan),where=den>0)
  if match is None:assert np.isclose(roc_auc_score(y,s),a[0],atol=1e-12,rtol=0)
  if i==0:base=a
  diff=a-base
  out.append([tag,scope,label,k,len(y),sum(y),m,fam_pos,fam_neg,int(den[0]),a[0],*np.nanquantile(a[1:],[.025,.975]),cols[0],diff[0],*np.nanquantile(diff[1:],[.025,.975]),np.isfinite(a[1:]).sum()])
common='dp dlog trace abs_dp pre post binary_brier'.split()
legal='odds margin logmargin negH top brier tv js kl'.split()
all_mc=common+legal+['vocab']
short=common+['wrap']
core='dp dlog trace odds margin logmargin negH abs_dp'.split()
def f4(x):
 for kind,d in [('mc',x[x.mc==1].copy()),('short',x[x.mc==0].copy())]:
  mc=kind=='mc'
  cols=all_mc+['wrap'] if mc else short
  few=core if mc else ['dp','dlog','trace','abs_dp']
  for scope,g in [('all',d),('before0',d[d.before==0]),('failed',d[d.y==0]),('successful',d[d.y==1]),('unfiltered_extra',d[d.kept==0])]:
   report(kind,scope,g,'rise',cols+['start','peak','prior','two'])
  report(kind,'matched_F4_start',d,'rise',few,['before'])
  report(kind,'same_question',d,'rise',few,['uid'])
  report(kind,'same_question_depth',d,'rise',few,['uid','k'])
  for name,g in d.groupby('bench'):report(kind,name,g,'rise',few)
  if d.kept.sum():report(kind,'old_screen',d[d.kept==1],'rise',cols+['detail','gray','dual_gray']+(['p_resid','p_text'] if mc else []))
  d['hurt']=(d.after<d.before).astype(int)
  inv=d.copy();inv[few]=-inv[few]
  report(kind,'decline_reverse_scores',inv,'hurt',few)
  for horizon in (1,2):
   v=d[d['after'+str(horizon)].notna()].copy()
   v['end_gain']=(v['after'+str(horizon)]>v.before).astype(int)
   v['next_gain']=(v['after'+str(horizon)]>v.after).astype(int)
   for score in (['dp','dlog','trace','odds','margin'] if mc else ['dp','dlog','trace']):
    v['net']=v[score]+v[score+'1']
    v['smooth']=.75*v[score]+.25*v[score+'1']
    v['discount']=v[score]+.8*v[score+'1']
    v['later']=v[score+'1']
    if horizon==2:
     v['net']+=v[score+'2']
     v['discount']+=.64*v[score+'2']
     v['later']+=v[score+'2']
    v['discount']/=sum(.8**j for j in range(horizon+1))
    report(kind,'window'+str(1+horizon)+'_'+score,v,'end_gain',[score,'net','smooth','discount','later'])
   report(kind,'future_only'+str(horizon),v,'next_gain',few)
def spatial(tag,d):
 actions='cap box full eos abs_cap abs_box abs_full cap_real box_real full_real cap_sum box_sum full_sum'.split()
 for lab in ['touch','shift','cov90','y']:
  for scope,g in [('all',d),('never',d[d.never==1]),('touched_before',d[d.never==0])]:
   report(tag,scope,g,lab,all_mc+actions+(['raw_old','neutral_old'] if 'raw_old' in g else []))
  if lab!='y':
   report(tag,'matched_question',d,lab,core,['uid'])
   report(tag,'matched_benchmark',d,lab,core,['bench'])
   report(tag,'matched_depth_bench',d,lab,core,['bench','k'])
   for scope,g in [('k2',d[d.k==2]),('k3_5',d[d.k.between(3,5)]),('k6_11',d[d.k>=6]),*list(d.groupby('bench'))]:
    report(tag,scope,g,lab,core)
   if tag=='S':report(tag,'exact_prefix',d,lab,core,['uid','prefix'])
   if tag=='B':
    omit=set(pd.read_csv(P.parent/'action_likelihood_20261221/S_rows.csv').sha)
    report(tag,'no_shared_images',d[~d.sha.isin(omit)],lab,core)
 z=d[['uid','rep','k','post']+core].copy()
 z.k+=1
 v=d.merge(z,on=['uid','rep','k'],suffixes=('','_lag'),validate='1:1')
 assert np.allclose(v.post_lag,v.pre)
 for lab in ['touch','cov90','shift']:
  report(tag,'prior_changes',v,lab,[s+'_lag' for s in core])
for t in sys.argv[1:]:
 out.clear();d=pd.read_csv(P/(t+'.csv'),float_precision='round_trip')
 if t=='F4':f4(d)
 else:spatial(t,d)
 a=pd.DataFrame(out,columns='tag scope label signal n pos families pos_fam neg_fam pairs auc lo hi baseline diff dlo dhi valid'.split())
 a.to_csv(P/(t+'_auc.csv'),index=False)
 print(t,len(a))
 print(a.query("scope=='all'").pivot(index='signal',columns=['tag','label'],values='auc').round(3).to_string())
