from baseline import *
from common import *
import subprocess
for f in ['sft.lock','follow.lock']:subprocess.run(['sha256sum','-c',f],cwd=L,check=True)
items=pd.read_csv(O/'items.csv').set_index('uid')
assert set(items.index)==set(panel)
out=[]
models=['SFT','SFTGRPO','A51','B51','K']
for u,x in panel.items():
 assert fam(u)==items.loc[u,'family']
 for m in models:
  if m in db:
   r=db[m][u];boxes=r['boxes_abs'];y=int(r['strict']['correct']);sizes=r['presented_images']
   assert len(boxes)==r['n_crops'] and boxes==[t['box_abs'] for t in r['turns'] if t.get('box_abs') is not None]
   if m=='A51':assert boxes==z[u][m]['b'] and y==z[u][m]['y']
  else:
   a=z[u][m];boxes=a['b'];sizes=a['sizes'];y=a['y']
  assert len(sizes)==len(boxes)+1 and list(present_size(*x['size']))==sizes[0]
  for b,sz in zip(boxes,sizes[1:]):
   assert 0<=b[0]<b[2]<=x['size'][0] and 0<=b[1]<b[3]<=x['size'][1] and list(present_size(b[2]-b[0],b[3]-b[1]))==sz
  refs=x['refs'];cov=np.array([[cover(b,t) for t in refs] for b in boxes] or [[0.]*len(refs)])
  first=cov[0].min();ever=cov.max(0).min()
  if m in ['B51','K']:assert (first>=.9)==items.loc[u,m[0]+'first'] and (ever>=.9)==items.loc[u,m[0]+'ever']
  out.append(dict(uid=u,model=m,bench=x['bench'],family=fam(u),nt=len(refs),y=y,n=len(boxes),zero=int(not boxes),any1=int(cov[0].max()>=.9),first=int(first>=.9),f50=int(first>=.5),f100=int(first>=1),ever=int(ever>=.9),firstcov=first,firstbox=json.dumps(boxes[:1]),after=int(ever>=.9 and first<.9)))
v=pd.DataFrame(out)
v.to_csv(L/'official_rows.csv',index=False)
agg=[];dif=[]
for tag,g in [('all',v),('single',v[v.nt==1]),('multi',v[v.nt>1]),*v.groupby('bench'),*[(b+'1',g) for b,g in v[v.nt==1].groupby('bench')]]:
 for m in models:
  x=g[g.model==m].set_index('uid').sort_index();b=g[g.model=='SFT'].set_index('uid').loc[x.index]
  agg.append(dict(group=tag,model=m,items=len(x),families=x.family.nunique(),**x[['zero','any1','first','ever','y','f50','f100','after']].sum(),mean_n=x.n.mean()))
  if m in ['B51','K']:
   for metric in ['first','ever','y','n']:
    d=x[metric]-b[metric];dif.append([tag,m,metric,len(x),sum(d>0),sum(d<0),*ci(x,d)])
a=pd.DataFrame(agg);a.to_csv(L/'official.csv',index=False);print(a.iloc[:15].round(2).to_string(index=False))
pd.DataFrame(dif,columns='group model metric n up down delta lo hi'.split()).to_csv(L/'official_delta.csv',index=False)
p=pd.read_csv(O/'pilot.csv')[['id','uid','target','pfr','Bfirst','By','caption','question']].rename(columns=dict(target='bt',pfr='bp',caption='bc'))
p=p.merge(pd.read_csv(L/'sft_target.csv'),on='id').merge(pd.read_csv(L/'sft_follow.csv'),on='id',suffixes=('_target','_pfr')).merge(v[v.model=='SFT'],on='uid')
p['sc']=[cap(db['SFT'][u]) for u in p.uid]
p['both']=(p.target=='Y')&(p.bt=='Y')
assert len(p)==48 and (p.n>0).all()
p.to_csv(L/'cases.csv',index=False)
for m,c,f in [('SFT','target','first'),('B51','bt','Bfirst')]:
 r=p[p[c]=='Y'];print(m,len(r),r[f].sum(),ci(r,r[f]),p[f].sum(),p[p.both][f].sum(),p.both.sum())
print(p.loc[p.both&(p.Bfirst!=p['first']),['uid','Bfirst','first','By','y']])
print(p.loc[p.id.isin([19,25,35,43]),['uid','Bfirst','first','By','y','n']])
