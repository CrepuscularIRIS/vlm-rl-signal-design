"""Frozen-history Gold prediction checks. Reads archived logits, never calls a model."""
from pathlib import Path
import json,hashlib
from collections import Counter
import pandas as pd
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent
P=D.parent/'probe';R=D/'receipt'
arms=['A51','B51','SG51'];vv=['raw','neutral','supplement']
def lines(f):
 return [json.loads(a) for a in Path(f).read_text().splitlines()]
def load():
 t=pd.read_csv(P/'paired.csv')
 assert len(t)==96 and t.uid.nunique()==t.sha.nunique()==32 and not t.duplicated(['arm','uid']).any()
 assert t.groupby('uid').arm.nunique().min()==3
 assert t.groupby('uid').ref.nunique().max()==1
 assert t.groupby('uid').sha.nunique().max()==1
 assert t[vv].sum().tolist()==[14,46,36]
 order=[];rows=[]
 for m in arms:
  base=json.loads((P/(m+'.json')).read_text())
  pf=json.loads((P/'receipt'/(m+'_pf.json')).read_text())
  samples=pd.DataFrame(lines(P/'receipt'/(m+'_results.jsonl')))
  assert len(samples)==384 and samples.arm.eq(m).all()
  assert samples.groupby(['uid','rep']).seed.nunique().max()==1
  assert not samples.duplicated(['uid','variant','rep']).any()
  assert samples.groupby(['uid','variant']).size().eq(4).all()
  scores=lines(R/(m+'.jsonl'))
  assert len(scores)==len(pf)==96
  for i,a in enumerate(base):
   c=a['case'];u=c['uid'];label=c['answer']
   e=t.loc[(t.arm==m)&(t.uid==u)].iloc[0]
   assert e.ref==label and e.sha==a['sha'] and len(a['t'])==e.crops
   z=dict(arm=m,uid=u,bench=e.bench,ref=label,sha=e.sha,crops=e.crops,original_submit=e.submitted)
   checks=pf[3*i:3*i+3]
   assert checks[0]['pixel']==checks[1]['pixel']==checks[2]['pixel'][:len(checks[0]['pixel'])]
   for j,v in enumerate(vv):
    s=scores[i*3+j];order.append(' '.join([m,u,v]))
    assert all(s[k]==val for k,val in checks[j].items())
    assert [s['arm'],s['uid'],s['variant']]==[m,u,v]
    assert s['length']<32768 and s['options']==list(c['choices'])
    y=samples[(samples.uid==u)&(samples.variant==v)].sort_values('rep')
    assert len(y)==4 and y.y.sum()==e[v]
    assert ((y.legal & (y.ans==label)).astype(int)==y.y).all()
    q=softmax(s['logits']);l=s['options'];ix=l.index(label)
    assert len(q)==len(l) and np.allclose(q,s['probs'],atol=1.e-12,rtol=1.e-12)
    z.update({v:int(e[v]),'G_'+v:q[ix],'top_'+v:l[q.argmax()],'rank_'+v:1+(q>q[ix]).sum(),
     'n_'+v:s['n'],'legal_'+v:int(y.legal.sum()),'answers_'+v:' '.join(y.ans.fillna('-').astype(str))})
   rows.append(z)
 assert order==(R/'issued').read_text().splitlines() and len(set(order))==288
 d=pd.DataFrame(rows).sort_values(['bench','uid','arm']).reset_index(drop=True)
 assert d.groupby('bench').size().tolist()==[48,48]
 for k,v0,v1 in [('caption','raw','neutral'),('detail','neutral','supplement')]:
  d['D_'+k]=d['G_'+v1]-d['G_'+v0]
  d['Y_'+k]=(d[v1]-d[v0])/4
  d['match_'+k]=np.sign(d['D_'+k])==np.sign(d['Y_'+k])
 d.to_csv(D/'histories.csv',index=False)
 return d

def auc(y,x):
 if not np.any(y) or np.all(y):return np.nan
 return roc_auc_score(y,x)
def div(a,b):
 return np.divide(a,b,out=np.full(np.shape(a),np.nan,dtype=float),where=b!=0)
def auc_mat(y,x):
 a=rankdata(x,axis=1)
 n=y.sum(1)
 return div((a*y).sum(1)-n*(n+1)*.5,n*(x.shape[1]-n))
def rho(x,y):
 a=rankdata(x,axis=1);b=rankdata(y,axis=1)
 a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
 return div((a*b).sum(1),np.sqrt((a*a).sum(1)*(b*b).sum(1)))
def calc(d):
 rng=np.random.default_rng(20261219)
 ids=np.arange(96).reshape(32,3)
 assert all(d.loc[r,'uid'].nunique()==1 for r in ids)
 bs=np.concatenate([rng.integers(0,16,(5000,16)),rng.integers(16,32,(5000,16))],axis=1)
 ix=np.vstack((ids.ravel(),ids[bs].reshape(5000,96)))
 out=[]
 def emit(metric,x):
  assert len(x)==5001
  lo,hi=np.nanquantile(x[1:],[.025,.975])
  out.append(dict(metric=metric,point=x[0],low=lo,high=hi,valid_repeats=np.isfinite(x[1:]).sum()))
 for v in vv:
  x=d['G_'+v].values[ix];y=d[v].values[ix]/4
  emit(v+'_G',x.mean(1));emit(v+'_Y',y.mean(1))
  emit(v+'_auc_any',auc_mat(y>0,x))
  emit(v+'_rho',rho(x,y))
 for k,v0,v1 in [('caption','raw','neutral'),('detail','neutral','supplement')]:
  x=d['D_'+k].values[ix];y=d['Y_'+k].values[ix];base=d['G_'+v0].values[ix];after=d['G_'+v1].values[ix]
  emit(k+'_D',x.mean(1));emit(k+'_Y',y.mean(1))
  emit(k+'_sign',div(((x*y)>0).sum(1),(y!=0).sum(1)))
  emit(k+'_auc',auc_mat(y>0,x));emit(k+'_rho',rho(x,y))
  emit(k+'_auc_after',auc_mat(y>0,after))
  emit(k+'_auc_diff_vs_after',auc_mat(y>0,x)-auc_mat(y>0,after))
  emit(k+'_auc_before',auc_mat(y>0,base))
  for name,mask in [('positive',x>0),('nonpositive',x<=0),('improved',y>0),('same',y==0),('worse',y<0)]:
   emit(k+'_mean_D_'+name,div((x*mask).sum(1),mask.sum(1)))
   emit(k+'_mean_Y_'+name,div((y*mask).sum(1),mask.sum(1)))
  emit(k+'_lift',div((y*(x>0)).sum(1),(x>0).sum(1))-div((y*(x<=0)).sum(1),(x<=0).sum(1)))
 pd.DataFrame(out).to_csv(D/'metrics.csv',index=False)
 print(pd.DataFrame(out).round(4).to_string(index=False))
 groups=[('all',d),*d.groupby('arm'),*d.groupby('bench'),('raw_zero',d[d.raw==0]),('all_zero',d[d[vv].sum(axis=1)==0]),('all_legal',d[(d.legal_neutral==4)&(d.legal_raw==4)])]
 # Post-hoc check of examples flagged for answer/rationale disagreement in the original report.
 groups+=[('exclude_prior_91_95',d[~d.uid.isin(['o3bench:91','o3bench:95'])])]
 groups+=[('omit_'+key,d[d.uid!=key]) for key in d.uid.unique()]
 s=[]
 for name,g in groups:
  for k in ['caption','detail']:
   x=g['D_'+k];y=g['Y_'+k]
   s.append(dict(group=name,contrast=k,n=len(x),increase=int((y>0).sum()),decrease=int((y<0).sum()),flat=int((y==0).sum()),D=x.mean(),Y=y.mean(),D_pos=(x>0).sum(),hit_up=((x>0)&(y>0)).sum(),hit_down=((x<0)&(y<0)).sum(),auc=auc(y>0,x),rho=x.corr(y,method='spearman') if y.nunique()>1 else np.nan))
 pd.DataFrame(s).to_csv(D/'groups.csv',index=False)
 print(pd.DataFrame(s).head(18).round(4).to_string(index=False))
 print(pd.crosstab(np.sign(d.D_caption),np.sign(d.Y_caption)))
 print(d[d.uid.isin(['o3bench:283','o3bench:95','o3bench:91','o3bench:2','treebench:138'])][['arm','uid','ref','raw','neutral','supplement','G_raw','G_neutral','G_supplement','top_raw','top_neutral','top_supplement']].round(5).to_string(index=False))
if __name__=='__main__':calc(load())
