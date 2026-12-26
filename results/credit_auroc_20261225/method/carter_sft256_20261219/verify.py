from analyze import panel_labels,D,np,json,Counter
from sklearn.metrics import roc_curve,auc
import pandas as pd
data=panel_labels()
z=np.load(D/'features.npz');H=z['H']
meta=json.loads(str(z['meta']))
assert H.shape==(256,36,2560) and min(v['cos'] for v in meta)>.98
p=pd.read_csv(D/'predictions.csv');m=pd.read_csv(D/'metrics.csv')
assert not p.duplicated(['mode','uid']).any()
assert all(g.family.nunique()==len(g) for k,g in p.groupby('mode'))
for r in m.itertuples():
 a=p[p['mode']==r.mode]
 if r.subset=='complete':a=a[a.first8]
 elif r.subset=='mc':a=a[a.source!='vp']
 elif r.subset!='all':a=a[a.source==r.subset]
 a=a[(a.k==0)|(a.k>=r.m)]
 positive=a.k==0;s=a[r.model]
 assert sum(positive)==r.n_pos and sum(~positive)==r.n_neg
 f,t,_=roc_curve(positive,s)
 assert abs(auc(f,t)-r.auroc)<1e-10
 if not np.isnan(r.balanced_acc):
  assert abs(.5*((s[positive]>=.5).mean()+(s[~positive]<.5).mean())-r.balanced_acc)<1e-9
 ranks=[]
 for src,df in a.groupby('source'):
  score=df[r.model]
  ranks.extend(.5 if v==w else int(v>w) for v in score[df.k==0] for w in score[df.k>0])
 if ranks:assert abs(np.mean(ranks)-r.within_source)<1e-9
 assert len(ranks)==r.pairs
print('PASS',len(m),'metrics; unique fold assignments',p.groupby(['mode','fold']).size().to_dict())
print('label distribution',[(v['source'],v['valid']) for v in data if v['valid']!=8])
from scipy.special import expit
z=np.load(D/'folds.npz')
u={r['uid']:i for i,r in enumerate(data)}
for row in p[p['mode']=='valid8'].itertuples():
 for k in ('all_layers','last_layer'):
  x=H[u[row.uid]].astype(float)
  x=x.ravel() if k=='all_layers' else x[-1]
  b=z[f'{k}_{row.fold}']
  assert abs(expit(x@b[1:]+b[0])-getattr(row,k))<1e-8
print('PASS saved heads')
for field in ['uid','prompt','pixels','family','label_prompt']:
 assert len(set(r[field] for r in data))==256
print('PASS independent identifiers and input hashes')
assert all((r['source']=='vp')==(r['kind']=='G4') for r in data)
for mode,field in [('valid8','k'),('first8_strict','k0')]:
 for row in p[p['mode']==mode].itertuples():
  assert row.k==data[u[row.uid]][field]
print('PASS labels and source format mapping')
