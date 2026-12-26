from data import *
import numpy as np, pandas as pd
from PIL import Image
import subprocess
for f in ['intent','instance','following']: subprocess.run(['sha256sum','-c',f+'.lock'],cwd=O,check=True)
def area(b):return (b[2]-b[0])*(b[3]-b[1])
def sides(b,r):
 return [max(0,min(b[k+2],r[k+2])-max(b[k],r[k])) for k in (0,1)]
def check(b,w,h):
 assert 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h,(b,w,h)
def targetstats(b,r,size):
 a,d=sides(b,r)
 return [a*d/area(r),a*d/area(b),a*size[0]/(b[2]-b[0]),d*size[1]/(b[3]-b[1])]
old=pd.read_csv(E/'vs_B51.csv',keep_default_na=False).set_index('uid')
first=pd.read_csv(E/'first.csv').set_index('uid')
assert len(panel)==941 and len(set(fam(u) for u in panel))==790
cache={};rows=[];detail=[]
for u,x in panel.items():
 w,h=x['size'];f=fam(u);rs=x['refs'];bench=x['bench']
 if f not in cache:
  img=Path(ps[f]);assert sha(img.read_bytes())==f
  with Image.open(img) as im:cache[f]=im.size
 assert cache[f]==(w,h)
 r=read(T/f'receipt/rows/{u}.json')
 assert r['uid']==u and r['boxes'].get('nat')==x['nat'] and r['boxes']['target']==x['target']
 for b in rs+[x['target']]:check(b,w,h)
 n=r['answers'].get('nat');ref=r['answers']['target']
 row=dict(uid=u,bench=bench,family=f,nt=len(rs),single=int(len(rs)==1),ref=ref['Y'],refvalid=int(ref['legal']),nat=n['Y'] if n else np.nan,natvalid=int(n['legal']) if n else 0)
 for k,m in [('B','B51'),('K','K')]:
  a=z[u][m];bs=a['b'];sizes=a['sizes'];N=len(bs)
  assert len(sizes)==N+1 and a['n']==N==old.at[u,k+'n'] and a['y']==old.at[u,k+'y']
  if k=='B':assert (bs[0] if N else None)==x['nat'] and a['y']==x['Y']
  assert list(present_size(w,h))==sizes[0]
  full=np.zeros((12,len(rs)))
  for i,b in enumerate(bs):
   check(b,w,h);sz=sizes[i+1];assert list(present_size(b[2]-b[0],b[3]-b[1]))==sz
   for j,t in enumerate(rs):
    c,o,px,py=targetstats(b,t,sz)
    full[i,j]=c
    detail.append([u,m,i+1,j+1,a['src'][i],*b,*t,*sz,c,o,px,py,min(px,py)])
  cum=np.maximum.accumulate(full,axis=0).min(axis=1)
  hit=cum>=.90
  assert hit[0]==bool(first.at[u,k+'hit'])
  assert hit[-1]==(float(old.at[u,k+'hit'] or 'inf')<=11)
  if N:assert a['src'][0]=='original_image'
  row.update({k+kk:v for kk,v in dict(n=N,y=int(a['y']),nocrop=int(N==0),any1=int(full[0].max()>=.9),
    first=int(hit[0]),C50=int(cum[0]>=.5),C100=int(cum[0]>=1),ever=int(hit[-1]),all2=int(hit[1]),all3=int(hit[2]),
    onecrop=int(full.min(axis=1).max()>=.9),more=int(N>1),wrongcover=int(hit[-1] and not a['y']),
    okmiss=int(not hit[-1] and a['y']),frac=area(bs[0])/(w*h) if N else 0).items()})
 row['same']=int(all(z[u][m]['n']>0 for m in ('B51','K')) and z[u]['B51']['t'][0].split('<grounding>')[0]==z[u]['K']['t'][0].split('<grounding>')[0])
 rows.append(row)
a=pd.DataFrame(detail,columns='uid arm turn target source x0 y0 x1 y1 tx0 ty0 tx1 ty1 width height coverage occupancy shown_w shown_h short'.split())
a.to_csv(O/'turn_target.csv',index=False)
v=pd.DataFrame(rows)
v.to_csv(O/'items.csv',index=False)
assert (v.ref.sum(),v.nat.sum(),v.nat.count())==(480,446,940)
assert (v.Bever.sum(),v.Kever.sum())==(424,456)
print('checked',len(cache),len(v),len(a),v.same.sum())
def panels(v):
 return [('all',v),*v.groupby('bench')]
def table(v,file):
 out=[]
 for b,g in panels(v):
  for arm in 'BK':
   r=dict(bench=b,arm=arm,n=len(g),fam=g.family.nunique())
   for c in 'nocrop y any1 first C50 C100 all2 all3 onecrop ever wrongcover okmiss'.split():r[c]=g[arm+c].sum()
   out.append(r)
 t=pd.DataFrame(out);t.to_csv(O/file,index=False);print(t.to_string(index=False))
table(v,'all.csv');s=v[v.single.eq(1)].copy();table(s,'single.csv')
def interval(g,y):
 labels,idx=np.unique(g.family,return_inverse=True)
 yy=np.bincount(idx,weights=np.asarray(y,dtype=float));n=np.bincount(idx)
 rng=np.random.default_rng(20261221);vals=[]
 for _ in range(20):
  i=rng.integers(len(n),size=(500,len(n)));vals.extend(yy[i].sum(1)/n[i].sum(1))
 return np.quantile(vals,[.025,.975])
ci=[]
def test(b,g,name,y):
 if len(g):
  lo,hi=interval(g,y);ci.append([b,name,len(g),g.family.nunique(),y.sum(),y.mean(),lo,hi])
out=[]
for b,g in panels(s):
 for arm in 'BK':
  m=g[g[arm+'first'].eq(0)&g[arm+'nocrop'].eq(0)]
  l=a[(a.arm==('B51' if arm=='B' else 'K'))&(a.turn==1)&a.uid.isin(g.loc[g[arm+'first'].eq(1),'uid'])]
  out.append(dict(bench=b,arm=arm,miss=len(m),more=m[arm+'more'].sum(),r1=m[arm+'all2'].sum(),r2=m[arm+'all3'].sum(),ever=m[arm+'ever'].sum(),recover_correct=(m[arm+'ever']*m[arm+'y']).sum(),correct=m[arm+'y'].sum(),med_occ=l.occupancy.median(),med_short=l.short.median()))
  test(b,m,'recovered_'+arm,m[arm+'ever'])
 for c in ['first','ever','y']:test(b,g,'K-B_'+c,g['K'+c]-g['B'+c])
 for cond,t in [('single',g),('hit',g[g.Bfirst==1]),('miss',g[g.Bfirst==0])]:
  for valid in [False,True]:
   m=t[t.nat.notna()] if not valid else t[t.natvalid*t.refvalid==1]
   if not len(m):continue
   tag=cond+('_legal' if valid else '')
   test(b,m,tag+'_direct',m.nat);test(b,m,tag+'_target',m.ref);test(b,m,tag+'_effect',m.ref-m.nat)
   test(b,m,tag+'_gain',((m.ref==1)&(m.nat==0)).astype(int));test(b,m,tag+'_loss',((m.ref==0)&(m.nat==1)).astype(int))
pd.DataFrame(out).to_csv(O/'recovery.csv',index=False)
t=pd.DataFrame({'uid':sample,'id':range(1,49),'caption':[caption(u) for u in sample],'question':[q[u].split('(A)')[0].strip() for u in sample]})
for f in ['intent','instance','following']:t=t.merge(pd.read_csv(O/(f+'.csv')),on='id',validate='one_to_one')
t=t.merge(v,on='uid',validate='one_to_one').merge(a[(a.arm=='B51')&(a.turn==1)&a.uid.isin(sample)],on='uid',validate='one_to_one',suffixes=('','_idx'))
def zone(r):
 w,h=panel[r.uid]['size'];x=(r.tx0+r.tx1)/2/w;y=(r.ty0+r.ty1)/2/h
 return r.where!='*' and all(dict(R=x>=.5,L=x<.5,C=1/3<=x<=2/3,T=y<.5,B=y>=.5)[k] for k in r.where)
t['zone']=[zone(r) for r in t.itertuples()]
t['pfr']=['N' if 'N' in r else 'U' if 'U' in r else 'Y' for r in t[['object','spatial','scale']].values]
assert len(t)==48 and t.family.nunique()==48
t.to_csv(O/'pilot.csv',index=False)
for b,g in panels(t):
 for c in ['object','spatial','scale','pfr','intent','target']:
  m=g[g[c].isin(['Y','N'])];test(b,m,c,(m[c]=='Y').astype(int))
 for name,sel in [('raw',g.Bn>0),('intent',g.intent=='Y'),('zone',(g.intent=='Y')&g.zone),('target',g.target=='Y')]:
  m=g[sel]
  for col in ['C50','first','C100','ever','y']:test(b,m,name+'_B'+col,m['B'+col])
  test(b,m,name+'_unified',m.nat);test(b,m,name+'_ref',m.ref)
print(t[['id','uid','target','pfr','coverage','short','nat','ref','By']].round(2).query('coverage<.90 or By==0 or nat==0').to_string(index=False))
pd.DataFrame(ci,columns='bench metric n families sum mean lo hi'.split()).to_csv(O/'ci.csv',index=False)
