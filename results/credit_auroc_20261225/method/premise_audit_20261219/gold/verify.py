"""Recalculate estimates with independent formulas and audit the experimental unit."""
from pathlib import Path
import json, numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,roc_curve,auc
from collections import Counter
D=Path(__file__).resolve().parent
d=pd.read_csv(D/'histories.csv',float_precision='round_trip')
m=pd.read_csv(D/'metrics.csv').set_index('metric')
assert (D/'receipt/sequence.exit').read_text().strip()=='0'
g=pd.read_csv(D/'groups.csv')
def test(key,real):
 val=m.loc[key,'point']
 assert abs(val-real)<1e-10,(key,val,real)
print('time, GPU')
for a in ('A51','B51','SG51'):
 p=D/'receipt'
 print(a,int((p/(a+'.end')).read_text())-int((p/(a+'.start')).read_text()),(p/(a+'.gpu')).read_text().splitlines()[-2:])
 for item in map(json.loads,(p/(a+'.jsonl')).read_text().splitlines()):
  cell=d[(d.uid==item['uid'])&(d.arm==a)].iloc[0];z=np.array(item['logits'])
  ix=item['options'].index(cell.ref)
  assert abs(1./np.exp(z-z[ix]).sum()-cell['G_'+item['variant']])<1.e-12
for k in ['raw','neutral','supplement']:
 test(k+'_G',d['G_'+k].mean());test(k+'_Y',d[k].sum()/384)
 test(k+'_auc_any',roc_auc_score(d[k]>0,d['G_'+k]))
 test(k+'_rho',spearmanr(d[k],d['G_'+k]).statistic)
for k,a,b in [('caption','raw','neutral'),('detail','neutral','supplement')]:
 x=d['G_'+b]-d['G_'+a]; y=d[b]-d[a]
 assert np.allclose(x,d['D_'+k]) and np.array_equal(y/4,d['Y_'+k])
 test(k+'_D',sum(x)/96);test(k+'_Y',sum(y)/384)
 test(k+'_rho',spearmanr(x,y).statistic)
 test(k+'_sign',((x*y)>0).sum()/(y!=0).sum())
 test(k+'_auc',roc_auc_score(y>0,x))
 test(k+'_auc_after',roc_auc_score(y>0,d['G_'+b]))
 test(k+'_auc_before',roc_auc_score(y>0,d['G_'+a]))
 print(k,'sign table');print(pd.crosstab(np.sign(x),np.sign(y)))
 print('where changes, auc better vs worse',roc_auc_score(y[y!=0]>0,x[y!=0]))
 print('per problem')
 t=d.groupby('uid')[['D_'+k,'Y_'+k]].mean()
 print('auc for improved question',roc_auc_score(t['Y_'+k]>0,t['D_'+k]),'rho',t.corr(method='spearman').iloc[0,1])
 z=g[(g.contrast==k)&(g.group.str.startswith('omit_'))]
 print('LOO',z[['auc','rho','D','Y']].agg(['min','max']).to_dict())
 print('same model, same benchmark comparisons')
 r=[]
 for _,w in d.groupby(['arm','bench']):
  pos=w['Y_'+k]>0
  v=w['D_'+k]
  r.extend([.5 if i==j else float(i>j) for i in v[pos] for j in v[~pos]])
 print(len(r),np.mean(r))
 print('top changed',sum(d['top_'+a]!=d['top_'+b]),'top becomes gold',sum((d['top_'+a]!=d.ref)&(d['top_'+b]==d.ref)))
 for name,mask in [('positive',x>0),('nonpositive',x<=0),('improved',y>0),('same',y==0),('worse',y<0)]:
  test(k+'_mean_D_'+name,x[mask].mean());test(k+'_mean_Y_'+name,y[mask].mean()/4)
print('PASS 288 logits, outcomes, pairwise effects, threshold signs, correlations and AUROC')
