import pandas as pd, numpy as np
rng=np.random.default_rng(20261219)
v=pd.read_csv('f4_0.01.csv').sort_values(['uid','rep','k'])
# Exactly one history per post-crop prefix: pre-F4 of k+1 for each earlier state; pre/post F4 of final action.
data=[]
for (uid,rep),g in v.groupby(['uid','rep']):
 assert list(g.k)==list(range(2,len(g)+2))
 assert np.allclose(g.post.values[:-1],g.pre.values[1:])
 z=g.iloc[-1]
 scores=g.pre.values
 f=g.before.values/4
 j=int(np.argmax(scores))
 base=np.delete(f,j).mean()
 data.append([uid,rep,z.family,len(g)+1,z.Y,z.root,j+1,scores[j],scores[-1],z.post,f[j],base,f[-1],z.after/4,float(f[j]>=.75),z.after/4-f[-1],f[j]-base,f[j]-f[-1],f[j]-z.after/4,scores[j]-scores[-1],scores[j]-z.post])
q=pd.DataFrame(data,columns='uid rep family length y root peak_k peak prev end atPeak other atPrev atEnd strong change margin gapPrev gapEnd drop endDrop'.split())
q.to_csv('peak_path.csv',index=False)
out=[]
for key,d in [('all',q),('peakNotLast',q[q.peak_k<q.length-1]),('fell',q[q['drop']>.01]),('clearFall',q[q['drop']>.05]),('endsDown',q[q.endDrop>.05]),('olderHigher',q[(q['drop']>.01)&(q.peak>q.root+.01)])]:
 d=d.copy()
 f=d.groupby('family')[['atPeak','other','atPrev','atEnd','strong','margin','gapPrev','gapEnd']].mean()
 idx=rng.integers(len(f),size=(5000,len(f)))
 for col in f:
  x=f[col].values
  lo,hi=np.quantile(x[idx].mean(axis=1),[.025,.975])
  out.append([key,col,len(d),len(f),x.mean(),lo,hi,(d[col]>0).sum(),(d[col]==0).sum(),(d[col]<0).sum()])
pd.DataFrame(out,columns='slice metric paths families value lo hi positive zero negative'.split()).to_csv('check.csv',index=False)
