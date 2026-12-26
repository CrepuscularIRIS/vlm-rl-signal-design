from pathlib import Path
import pandas as pd, numpy as np,json
src=Path('../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw/formal_v1_grpo')
t=pd.read_csv('../gold_paths_20261219/SG.csv.gz')
tau=t.groupby('kind').tau.first().to_dict()
rows=[]
for line in next(src.glob('signed*/cost_rollouts.jsonl')).open():
 a=json.loads(line);f=a.get('fw')
 if not (f and a['terminal']=='answer' and not a['excluded'] and a['C']>=2):continue
 g=np.array(f['gold']);v=np.array(f['r']);d=g[-1]-g[0];l=abs(v).sum();assert abs(v.sum()-d)<1e-6
 e=tau[a['kind']]
 opp=v*d<0
 mass=abs(v[opp]).sum()/l if l else 0
 if abs(d)>e:
  assert abs(2*mass-(1-abs(d)/l))<1e-5
  assert np.isclose(abs(v/l-np.sign(d)*abs(v)/l).sum(),2*mass)
 hi=g[1:]>=.7
 label='lost' if hi.any() and not hi[-1] else ('recovered' if hi[-1] and (hi[:-1]&~hi[1:]).any() else 'other')
 rows.append(dict(uid=a['qid'],rep=a['i'],kind=a['kind'],n=a['C'],y=int(a['Y']),net=d,total=l,band='positive' if d>e else 'negative' if d< -e else 'near_zero',flip=opp.any(),big=(opp&(abs(v)>e)).any(),mass=mass,shape=label))
s=pd.DataFrame(rows)
assert len(s)==34767
s.to_csv('local_long_rows.csv.gz',index=False)
def tab(b,keys):
 return b.groupby(keys).agg(paths=('uid','size'),questions=('uid','nunique'),changed=('flip','sum'),material=('big','sum'),share=('mass','mean'),accuracy=('y','mean')).reset_index()
q=s[s.band!='near_zero']
z=pd.concat([tab(s,['kind','band']),tab(q,['kind']).assign(band='clear'),tab(q,['kind','shape']).assign(band='clear'),tab(q,['kind','y']).assign(band='clear',shape='by_outcome')],ignore_index=True)
z.to_csv('scale_stats.csv',index=False)
print(z.round(4).to_string(index=False))
# Same readout and real histories, only the neutral rewriting varies.
x=pd.read_csv('../gold_paths_20261219/B16.csv.gz').query('n>=2')
rows=[]
for k,u in x.groupby('kind'):
 r=u[[f'r{j}' for j in range(6)]].values;m=u[[f'm{j}' for j in range(6)]].values
 for label,p,b in [('step2plus',np.diff(r)[:,1:],np.diff(m)[:,1:]),('whole',u.rgain.values,u.mgain.values),('after_first',u.rlast.values-u.r1.values,u.mlast.values-u.m1.values)]:
  ix=np.isfinite(p);assert (ix==np.isfinite(b)).all()
  p=p[ix];b=b[ix];w=tau[k]
  def sign(v):return np.where(abs(v)<=w,0,np.sign(v))
  l=sign(p);h=sign(b)
  rows.append([k,label,len(p),(h==l).sum(),(h*l<0).sum(),((h==0)^(l==0)).sum(),(h*l>0).sum(),abs(p-b).mean()])
w=pd.DataFrame(rows,columns='kind interval count same opposite one_flat same_nonzero mae'.split())
assert (w.same+w.opposite+w.one_flat==w['count']).all()
w.to_csv('neutral_directions.csv',index=False);print(w.round(4).to_string(index=False))
