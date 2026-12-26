"""Descriptive only. A split by seeds checks within-question repeatability, no training."""
import numpy as np, pandas as pd
from itertools import combinations
def splits(title,df,key,alt='check'):
 t=df.pivot(index=['uid','rep'],columns='mode',values=key)
 z=(t[alt]-t.raw).unstack()
 assert z.shape[1]==4
 results=[]
 for pair in combinations(range(4),2):
  train=z[list(pair)].mean(axis=1)
  test=z[[k for k in range(4) if k not in pair]].mean(axis=1)
  results.append(((train>0).mean(), ((train>0)*test).mean()))
 print(title,'sampled positive/negative/flat',[(z.mean(axis=1)>0).sum().item(),(z.mean(axis=1)<0).sum().item(),(z.mean(axis=1)==0).sum().item()],
 'hindsight positive gain (pp)',round(100*z.mean(axis=1).clip(lower=0).mean(),3),
 '2+2 trigger frequency and held-out overall gain (%)',np.round(100*np.mean(results,axis=0),3))
p=pd.read_csv('panel_rows.csv')
for m,s in p[(p.level=='high')&(p.temp==.7)&(p.arm=='W')].groupby('model'):
 splits(m,s,'joint')
if __name__=='__main__':
 from pathlib import Path
 if Path('real_rows.csv').exists():
  d=pd.read_csv('real_rows.csv')
  for w in ['check','general','neutral']:
   splits('Natural '+w,d,'y',w)
  ok=d.groupby(['uid','rep']).legal.transform('all')
  print('all conditions legal, descriptive',d[ok].groupby('mode').agg({'y':['sum','size'],'nout':['mean','median']}))
  print('all rows',d.groupby('mode').nout.median())
  print('overlap of success and prior')
  old=pd.read_json('../premise_audit_20261219/probe/receipt/SG51_results.jsonl',lines=True)
  base=old[old.variant.isin(['raw','neutral'])].pivot_table(index='uid',columns='variant',values='y')
  now=d.pivot_table(index='uid',columns='mode',values='y')
  print(pd.crosstab(np.sign(base.neutral-base.raw),np.sign(now.neutral-now.raw)))
  print('common positive histories',list(now.index[(base.neutral>base.raw)&(now.neutral>now.raw)]))
