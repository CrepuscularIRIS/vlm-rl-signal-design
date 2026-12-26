from trends import *
for m in ['SG','B16']:
 d=pd.read_csv(m+'.csv.gz');rows=[]
 for x in d[d.n>=2].itertuples():
  vals=np.array([getattr(x,'r'+str(i)) for i in range(x.n+1)])
  f=np.where((vals[1:-1]>=.7)&(vals[2:]<.7))[0]+2
  if not len(f):continue
  k=f[0]
  rows.append(dict(uid=x.uid,rep=x.rep,k=k,kind=x.kind,family=x.family,wins=x.wins,y=x.y,n=x.n,src=x.src,peak=max(vals[1:k]),low=vals[k],last=vals[-1],drop=vals[k-1]-vals[k],next_gain=(vals[k+1]-vals[k]) if k<x.n else np.nan,continue_=k<x.n,cap=k==5,retake=max(vals[k:])>=.7,end_high=vals[-1]>=.7))
 a=pd.DataFrame(rows)
 a.to_csv(m+'_falls.csv',index=False)
 def stats(a,cols):
  return a.groupby(cols).agg(n=('y','size'),families=('family','nunique'),correct=('y','sum'),accuracy=('y','mean'),back=('retake','sum'),endhigh=('end_high','sum'),low=('low','mean'))
 print(m,stats(a,['kind','cap','continue_']).round(3).to_string())
 print(stats(a[a.continue_],['kind','retake','end_high']).round(3).to_string())
 stats(a,['kind','k','continue_']).to_csv(m+'_falls_by_k.csv')
 if m=='SG':
  print(stats(a[(a.kind=='G2')&a.continue_],['src','end_high']).round(3).to_string())
  print(stats(a[(a.kind=='G2')&a.continue_&(a.wins>0)&(a.wins<8)],['end_high']).round(3).to_string())
