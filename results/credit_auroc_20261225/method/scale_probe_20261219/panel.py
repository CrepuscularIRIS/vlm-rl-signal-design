import numpy as np,pandas as pd,json,gzip
from pathlib import Path
src=Path('../../ideaspark_run/condition-continue-credit/commit_retest_20261215')
bank=Path('../state_bank_20261218/bank')
def build():
 states=pd.read_json(bank/'state.jsonl',lines=True,precise_float=True)
 labs=pd.read_json(bank/'labels.jsonl',lines=True,precise_float=True)
 h=np.load(bank/'hidden.npz')
 assert (h['key']==states.key.values).all() and states.key.equals(labs.key)
 p=states.query("split=='panel' and readout in ['B','A','SFT']").copy()
 assert p.uid.nunique()==p.family.nunique()==152 and len(p)==456
 assert p.groupby('uid').prefix.nunique().eq(1).all() and p.budget.eq(4).all()
 p['fold']=p.family.map(lambda x:int(x,16)%5)
 p['id0']=p.index
 p['policyG']=p.gold
 for name,col in [('D0_raw','R'),('D1_raw','G'),('D1_neutral','N')]:
  d=pd.read_csv(src/(name+'.csv')).set_index('uid')
  assert d.index.is_unique and set(p.uid)==set(d.index)
  if col!='R':assert p.uid.map(d.sig).eq(p.prefix).all()
  if col=='G':assert np.allclose(p[p.readout=='B'].uid.map(d.F4),labs.loc[p[p.readout=='B'].index,'force'].apply(np.mean))
  p[col]=p.uid.map(d.G0_body)
 p['gap']=p.N-p.G
 p['ngain']=p.N-p.R
 p['gain']=p.G-p.R
 b=pd.read_csv('../gold_paths_20261219/B16.csv.gz')
 assert np.allclose(b.r1,b.uid.map(p[p.readout=='B'].set_index('uid').G))
 assert np.allclose(b.m1,b.uid.map(p[p.readout=='B'].set_index('uid').N))
 for col,f in [('futureN','mlast'),('futureG','rlast')]:
  p[col]=np.where(p.readout=='B',p.uid.map(b[b.n>1].groupby('uid')[f].mean())-p['N' if col=='futureN' else 'G'],np.nan)
 arr=np.stack(labs.loc[p.index,'draws'].to_list());F=np.stack(labs.loc[p.index,'force'].to_list())
 assert arr.shape==(456,8,2) and F.shape==(456,4)
 C=arr[:,:,0];Y=arr[:,:,1]
 p['stop']=F.mean(1);p['natural']=Y.mean(1);p['cost']=C.mean(1)
 assert np.allclose(p.natural,labs.loc[p.index,'Y']) and np.allclose(p.cost,labs.loc[p.index,'N'])
 p['value']=p.natural-p.stop
 p['nc']=(C>0).sum(1)
 p['conditional']=(Y*(C>0)).sum(1)/p.nc.replace(0,np.nan)-p.stop
 p['half1']=Y[:,::2].mean(1)-F[:,::2].mean(1);p['half2']=Y[:,1::2].mean(1)-F[:,1::2].mean(1)
 X=h['H'][p.index].astype(float)
 L=np.array(p.lp.to_list());L=L-L.mean(1,keepdims=True)
 assert np.isfinite(X).all()
 p.reset_index(drop=True,inplace=True)
 return p,X,L
if __name__=='__main__':
 p,X,L=build();print(p.groupby(['readout','mc']).agg(n=('uid','size'),conditional=('conditional','count'),f=('stop','mean'),y=('natural','mean'),value=('value','mean'),cost=('cost','mean'),futureN=('futureN','count')))
 print(pd.crosstab(p.mc,p.fold));print(p.groupby('readout').apply(lambda a:(a.policyG-a.G).abs().mean()))
 print(p.query('readout=="B"').groupby('bench').agg(n=('uid','size'),gap=('gap','mean')))
