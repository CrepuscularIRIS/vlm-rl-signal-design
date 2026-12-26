import pandas as pd,numpy as np
r=pd.read_csv('../neutral_kappa_20261219/replay_turns.csv')
g=['reader','uid','rep']
r=r.sort_values(g+['t'])
assert np.allclose(r[r.t>1].before,r.after.shift()[r.t>1])
r['peak']=r.groupby(g).before.cummax()
r['origin']=r.groupby(g).before.transform('first')
r['band']=np.where(r.kind=='G2',.0620973891,.01)
r['low']=r.peak-r.before>r.band
r['up']=r.after-r.before>r.band
r['rebound']=r.low&r.up
r['subpeak']=r.rebound&(r.after<=r.peak+r.band)
r['new']=r.after>r.peak+r.band
r['genuine']=r.subpeak&(r.peak>r.origin+r.band)
r['old']=r.peak-r[['origin','before']].max(axis=1)>r.band
j=['uid','rep','t','kind','family','y']
a,b=[r[r.reader==t].set_index(j) for t in ['raw','neutral']]
assert a.index.equals(b.index)
r.to_csv('two_scores.csv',index=False)
rows=[]
for kind in ['G2','G4','all']:
 for column in ['up','rebound','subpeak','genuine','new']:
  m=(a.kind==kind) if 'kind' in a.columns else a.index.get_level_values('kind')==kind
  if kind=='all':m=np.ones(len(a),bool)
  x=a[column][m];y=b[column][m]
  rows.append([kind,column,len(x),x.sum(),y.sum(),(x&y).sum(),(x&~y).sum(),(~x&y).sum(),y[y].index.get_level_values('family').nunique(),y[y].index.droplevel('t').nunique()])
t=pd.DataFrame(rows,columns='kind event calls raw neutral both only_raw only_neutral neutral_families neutral_paths'.split())
t.to_csv('two_scores_summary.csv',index=False)
print(t.to_string(index=False))
