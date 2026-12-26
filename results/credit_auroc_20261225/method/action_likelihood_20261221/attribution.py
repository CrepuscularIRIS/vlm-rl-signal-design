"""Accounting of log-likelihood differences. No causal interpretation."""
import numpy as np,pandas as pd,sys
for tag in sys.argv[1:] or ['S','B']:
 d=pd.read_csv(tag+'_rows.csv')
 cap=d.n_cap*d.cap;box=d.n_box*d.box;rest=d.n_full*d.full-cap-box
 counts=pd.DataFrame(dict(cap=cap.abs(),box=box.abs(),rest=rest.abs()))
 print(tag,'sum of unsigned field totals, shares',(counts.sum()/counts.sum().sum()).round(4).to_dict())
 print('medians',d[['cap','box','full']].abs().median().round(5).to_dict())
 print('rank correlations',d[['cap','box','full']].corr(method='spearman').round(4))
 print('rows median seconds',d[['sec_real','sec_blur','sec_pre','sec_post']].median().round(4).to_dict())
 print('finite metrics')
 for block,x in [('all',d),('never',d[d.never==1]),('touched_before',d[d.never==0])]:
  print(block,len(x),x.uid.nunique(),x.sha.nunique(),x.touch.sum(),x['shift'].sum(),x.cov90.sum(),x.y.sum())
 for key in ['cap','box','full']:
  print('sign',key,pd.crosstab(d[key]>0,d.touch).values.tolist())
 print('timing (ms), mean same-prefix Gold, mean low-res, mean pair, low-res to gold ratio')
 for name,g in [('all',d),('2',d[d.k==2]),('3-5',d[d.k.between(3,5)]),('6-11',d[d.k>5])]:
  if len(g):
   print(name,len(g),*[round(v,3) for v in (g.sec_pre.mean()*1000,g.sec_blur.mean()*1000,(g.sec_real+g.sec_blur).mean()*1000,g.sec_blur.mean()/g.sec_pre.mean())])
