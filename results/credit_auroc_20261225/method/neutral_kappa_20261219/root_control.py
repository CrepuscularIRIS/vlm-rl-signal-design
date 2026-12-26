from credit import kappa_group
import numpy as np,pandas as pd
d=pd.read_csv('replay_turns.csv',float_precision='round_trip')
ix=['uid','rep','t']
r,n=[d[d.reader==m].set_index(ix).sort_index() for m in ('raw','neutral')]
a=(r.before-n.before).abs()
print('root diff, mean max over subjects', a.groupby(level=0).first().agg(['mean','max']))
for anchor in ['raw','neutral']:
 t=[]
 for u in r.index.unique('uid'):
  for label,y in [('raw',r),('neutral',n)]:
   target=y.loc[u]
   root=(r if anchor=='raw' else n).loc[u].before.iloc[0]
   g=[[root]+v.after.tolist() for _,v in target.groupby(level=0)]
   tau,z=kappa_group(g)
   q=target.reset_index().copy()
   q['new']=np.concatenate(z);q['uid']=u
   t.append(q)
 joined=pd.concat(t)
 x,y=[joined[joined.reader==m].set_index(ix).sort_index() for m in ('raw','neutral')]
 print(anchor,'opposite',sum(x.new*y.new<0),'first',sum((x.new*y.new<0)&(x.index.get_level_values('t')==1)))
 for c in [x,y]:
  f=c[(c.y==0)&(c.base<0)]
  print(c.reader.iloc[0], 'reduced',sum(f.new>0),'flip',sum(f.base+.4*f.new>0),'B0 wins',sum((c.group=='ac')&((c.base+.4*c.new)*c.new<0)))
