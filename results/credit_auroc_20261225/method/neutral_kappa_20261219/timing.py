from pathlib import Path
import json,sys
import pandas as pd, numpy as np
sys.path.append('../sg_neutral_speed_20261219')
from summarize import history,critical
def load(p):
 d=pd.read_json(p,lines=True)
 assert len(d)==8 and len(d[['rank','mode']].drop_duplicates())==8
 assert (d.missed==0).all() and (d.requests==d.mc+d.short).all()
 a,b=[d[d['mode']==v].sort_values('rank').reset_index(drop=True) for v in ['raw','neutral']]
 assert (a.position!=b.position).all() and (a.logical==b.logical).all()
 return a,b
def stats(a,b):
 m=[]
 for lab,d in [('raw',a),('neutral',b)]:
  r=d[['elapsed_s','rewrite_s','plan_s','mc','short','mc_s','body_seconds','logical','requests','mc_tokens','mc_new','body_tokens','mc_fallback']].sum().to_dict()
  r.update(mode=lab,hit=1-r['mc_new']/r['mc_tokens'],slowest=max(d.elapsed_s))
  m.append(r)
 t=pd.DataFrame(m).set_index('mode')
 print(t.T.round(4).to_string())
 return t
def project(a,b,h):
 x=h.copy()
 coef={}
 for name,k,n in [('mc','mc_s','mc'),('body','body_seconds','short'),('prep','rewrite_s','requests')]:
  coef[name]=(b[k].sum()-a[k].sum())/a[n].sum()
 x['by_request']=x.elapsed_s+x.mc*coef['mc']+x.short*coef['body']+x.n*coef['prep']
 x['by_time']=x.elapsed_s+x.mc_s*(b.mc_s.sum()/a.mc_s.sum()-1)+x.body_s*(b.body_seconds.sum()/a.body_seconds.sum()-1)+x.n*coef['prep']
 out=[]
 for i,g in x.groupby('step'):
  r={'step':i,'sec':g.step_s.iloc[0],'gold':critical(g,'elapsed_s'),'requests':g.n.sum(),'mc':g.mc.sum(),'short':g.short.sum()}
  for m in ['by_request','by_time']:
   r[m]=critical(g,m)-r['gold']
   r[m+'_pct']=r[m]/r['sec']*100
  out.append(r)
 return pd.DataFrame(out)
if __name__=='__main__':
 r=Path('receipts')
 elapsed=int((r/'gpu.end').read_text())-int((r/'gpu.start').read_text())
 assert int((r/'gpu.exit').read_text())==0 and elapsed<=900
 a,b=load(r/'speed.jsonl')
 print('GPU seconds',elapsed,'raw mean absolute sorted deviation',np.average(a.mean_abs,weights=a.logical),'max',a.max_abs.max())
 assert (a.token_diff==0).all()
 t=stats(a,b);t.to_csv('cache.csv')
 h=history()
 v=project(a,b,h);v.to_csv('projection.csv',index=False)
 for start,end in [(1,1),(2,8),(9,16),(17,17),(17,50)]:
  print(start,end,v[v.step.between(start,end)].mean().round(3).to_dict())
 for i in range(4):
  u=project(a.drop(i),b.drop(i),h)
  print('omit',i,u[u.step.between(17,50)].by_request_pct.mean())
 print('rank',pd.concat([a,b])[['rank','mode','elapsed_s','mc','short','saved_again','mc_hit']].round(4).to_string(index=False))
