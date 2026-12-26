from trends import *
t=pd.read_csv('SG.csv.gz').query('n>=2')
rows=[]
for typ,q in t.groupby('kind'):
 for k in [2,3,4]:
  x=q[q.n>=k].copy()
  x['now']=x['r'+str(k)];x['prev']=x['r'+str(k-1)];x['peak']=x[['r'+str(j) for j in range(1,k)]].max(axis=1)
  x['high']=1.*(x.peak>=.7);x['cont']=1.*(x.n>k)
  for lab,z in [('all',x),('cont',x[x.n>k])]:
   a=z[z.y==1].merge(z[z.y==0],on=['uid','family'],suffixes=['1','0'])
   for h in [.025,.05,.10]:
    b=a[(a.now1-a.now0).abs()<=h].copy()
    feats=['now','prev','peak','high','cont']
    for f in feats:b[f]=b[f+'1']-b[f+'0']
    c=b.groupby(['family','uid'])[feats].mean().groupby(level=0).mean()
    for f,r in zip(feats,boot(c.values)):rows.append([typ,k,lab,h,f,len(b),len(c),*r])
out=pd.DataFrame(rows,columns='kind k sample h field pairs families diff lo hi'.split());out.to_csv('within.csv',index=False)
print(out.query("kind=='G2' and h==0.05 and field in ['peak','prev','cont'] and sample=='all'").round(4).to_string(index=False))
