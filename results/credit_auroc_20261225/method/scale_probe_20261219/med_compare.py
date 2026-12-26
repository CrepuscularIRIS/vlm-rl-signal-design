from pathlib import Path
import numpy as np,pandas as pd,json
C=Path('../../ideaspark_run/condition-continue-credit')
src=C/'commit_retest_20261215'
r=pd.read_csv(src/'whether_splits.csv.gz')
ref=json.load(open(src/'deep.json'))
cols=['rawG0_body','neutralG0_body','rawG0_body_one','neutralG0_body_one']
out=[]
for t,x in [('mixed',r[r.mixed&(r.supply>0)]),('ties',r[r.mixed]),('all',r[r.supply>0])]:
 a=x.groupby('uid')[cols].mean();n=len(a)
 av=x[cols].multiply(x.delta,axis=0).groupby(x.uid).mean()
 w=np.vstack([np.ones(n),np.random.default_rng(20261215).multinomial(n,[1/n]*n,10000)])/n
 g=(w@av.values-(w@a.values)*(w@x.groupby('uid').delta.mean().values)[:,None])*100
 for j,k in enumerate(cols):
  assert np.allclose([g[0,j],*np.quantile(g[1:,j],[.025,.975])],ref[t][k]['gain'],atol=1.e-6)
 for i,j in [(1,0),(3,2),(0,2),(1,3)]:
  diff=g[:,i]-g[:,j]
  out.append([t,n,len(x),cols[i],cols[j],g[0,i],g[0,j],diff[0],*np.quantile(diff[1:],[.025,.975])])
a=pd.DataFrame(out,columns='panel families splits left right scoreL scoreR diff lo hi'.split())
a.to_csv('paired_reader.csv',index=False)
print(a.round(3).to_string(index=False))
# Same eligible SG turns under previously discussed directional formulas, no group restandardization.
out=[]
for l in next((C/'sg51_mentor_20261219/raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl')).open():
 x=json.loads(l);f=x.get('fw')
 if not f or x['step']==1 or x['excluded']:continue
 assert len(f['actual_delta'])==len(f['r'])==x['C'] and np.allclose(np.asarray(f['actual_delta'])+f['base'],(np.asarray(f['z'])+f['base']).astype(np.float32),rtol=0,atol=1e-7)
 r=np.asarray(f['r']);D=f['gold'][-1]-f['gold'][0];L=abs(r).sum()
 assert abs(D-r.sum())<1e-6
 short=r/L if L else r*0;long=np.sign(D)*abs(short)
 out.append([x['qid'],x['i'],x['Y'],len(r),f['base'],np.abs(f['actual_delta']).sum(),abs(short).sum(),abs(long).sum(),(f['base']+np.array(f['actual_delta'])*1>0).sum(),((f['base']+short).astype(np.float32)>0).sum(),((f['base']+long).astype(np.float32)>0).sum()])
z=pd.DataFrame(out,columns='uid rep y n base sg_mass short_mass long_mass sg_pos short_pos long_pos'.split())
# Mixed here means nonzero GRPO on failure rows. No B0 can apply to such paths.
assert z.n.sum()==188643
z=z[(z.y==0)&(z.base<0)]
g=z.groupby(np.where(z.n==1,'one','multiple')).agg(paths=('uid','size'),turns=('n','sum'),sg_mass=('sg_mass','mean'),short_mass=('short_mass','mean'),long_mass=('long_mass','mean'),sg_pos=('sg_pos','sum'),short_pos=('short_pos','sum'),long_pos=('long_pos','sum'))
print(g.to_string());g.to_csv('direction_dose.csv')
