from panel import *
from sklearn.linear_model import Ridge
import re
p,h,l=build()
m=pd.read_csv('metrics.csv');q=pd.read_csv('predictions.csv.gz');d=pd.read_csv('paired.csv')
assert not q.duplicated(['family','model','target','type']).any()
assert q.groupby('family').fold.nunique().eq(1).all()
for v in m.itertuples():
 b=q[(q.model==v.model)&(q.target==v.target)&(q.type==v.type)]
 assert len(b)==v.n and np.isclose(((b.label-b[v.features])**2).mean(),v.mse)
idx=m.set_index(['model','type','target','features']).mse
assert all(np.isclose(idx[v.model,v.type,v.target,v.baseline]-idx[v.model,v.type,v.target,v.features],v.improve) for v in d.itertuples())
ix=p[(p.mc==1)&(p.readout=='B')].index
for k in ['value','cost']:
 x=q.query("model=='B' and type=='G2' and target==@k").set_index('uid')
 for f in range(5):
  tr=ix[p.fold[ix]!=f];te=ix[p.fold[ix]==f]
  feats=[]
  for mat in [p[['N']].values,h]:
   z=mat-mat[tr].mean(0)
   feats.append(z/np.sqrt(np.square(z[tr]).sum()/len(tr)))
  mat=np.hstack(feats)
  y=Ridge(alpha=1,solver='cholesky').fit(mat[tr],p[k][tr]).predict(mat[te])
  assert np.max(abs(y-x.loc[p.uid[te],'N+H'].values))<1e-8
s=pd.read_csv('align_events.csv')
assert len(s)==948 and s.family.nunique()==71
assert np.allclose(0.25*(s.after-s.before),s.delta)
v=s.groupby(['uid','rep']).first()
assert (v.whole!=v.suffix).sum()==71
z=pd.read_csv('align.csv')
for name,col in [('local','localAlign'),('whole','wholeAlign'),('suffix','suffixAlign')]:
 t=(np.sign(s[name])*(s.after-s.before)/4).groupby(s.family).mean().mean()
 assert np.isclose(t,z.query('scope=="all" and score==@col')['mean'].iloc[0])
b=pd.read_csv('cheap_predictions.csv.gz');w=pd.read_csv('weights.csv')
for f in range(5):
 a=b.query("kind=='G2' and fold==@f");r=w.query("kind=='G2' and model=='two' and fold==@f").iloc[0]
 assert np.allclose(a.two,r.intercept+r['first']*a.R+r.second*a.G)
assert not b.duplicated(['uid','rep','k']).any()
if Path('REPORT.zh.md').is_file():
 for lnk in re.findall(r'\]\(([^)]+)\)',Path('REPORT.zh.md').read_text()):assert Path(lnk.split('#')[0]).exists(),lnk
print('OK',len(m),'MSEs,',len(d),'paired gains, 5-fold sklearn replay, 948 actions, 71 discordant paths, low-cost coefficients, local links')
