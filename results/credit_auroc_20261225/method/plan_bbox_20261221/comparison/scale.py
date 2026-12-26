from baseline import *
from common import *
src=D/'step51_comparison_20261213/efficiency/raw.jsonl.gz'
assert sha(src.read_bytes())=='ba341f9e4c605d807219b8080f996ce3d560e7424a459f787b474c5d38689fa3'
name={'SFT':'SFT','SFTGRPO':'SFTGRPO','B':'B51','Qwen8BGRPO51':'8B'}
rows=[];table=[]
for line in gzip.open(src):
 m,u,bench,y,n,_,_,end,im,gt,ip,dims,b,v,ms,*_=json.loads(line)
 if m not in name:continue
 table.append([name[m],u,bench,y,n,im,gt,ip])
 if u not in panel:continue
 x=panel[u];ref=x['refs'];w,h=x['size']
 assert len(b)==len(ms)==n==len(v)-1 and v[0]==list(present_size(w,h))
 for a,(box,size,_source),vs in zip(b,ms,v[1:]):
  assert a==box and vs==size==list(present_size(a[2]-a[0],a[3]-a[1]))
  assert 0<=a[0]<a[2]<=w and 0<=a[1]<a[3]<=h
 cv=np.array([[cover(a,t) for t in ref] for a in b] or [[0.]*len(ref)])
 first=int(cv[0].min()>=.9);ever=int(cv.max(0).min()>=.9)
 rows.append(dict(model=name[m],uid=u,family=fam(u),nt=len(ref),bench=bench,y=y,n=n,first=first,ever=ever,by2=int(cv[:2].max(0).min()>=.9),by5=int(cv[:5].max(0).min()>=.9),zero=int(n==0),miss=int(n>0 and cv[0].max()==0),firstbox=json.dumps(b[:1]),area=(b[0][2]-b[0][0])*(b[0][3]-b[0][1])/(w*h) if b else np.nan))
t=pd.DataFrame(table,columns='model uid bench y n im gt ip'.split())
assert len(t)==8296*4 and not t.duplicated(['model','uid']).any()
print(t.groupby('uid')[['im','gt','ip']].nunique().max())
assert len(t.uid.unique())==8296 and t.groupby('uid')[['im','gt']].nunique().max().max()==1
print(t.groupby(['model','bench']).y.mean().unstack().T.round(4))
print(t.groupby(['model','bench']).y.mean().groupby('model').mean())
v=pd.DataFrame(rows)
assert len(v)==4*941
old=pd.read_csv(L/'official_rows.csv')
keys=['model','uid','first','ever','y','n','family']
assert len(v.merge(old,on=keys))==941*3
v.to_csv(L/'scale_rows.csv',index=False)
for tag,g in [('all',v),('single',v[v.nt==1]),('multi',v[v.nt>1])]:
 print(tag,g.groupby('model')[['first','by2','by5','ever','y','miss','zero']].sum(),g.groupby('model')[['n','area']].mean().round(4))
 a=g[g.model=='8B'].set_index('uid')
 for m in ['B51','SFTGRPO']:
  c=g[g.model==m].set_index('uid').loc[a.index]
  for k in ['first','ever','y']:
   print(m,k,np.round(ci(a,a[k]-c[k]),4))
  for label,mask in [('common miss',(a.miss==1)&(c.miss==1)),('partial or miss',(a['first']==0)&(c['first']==0)&(a.n>0)&(c.n>0)),('both hit',(a['first']==1)&(c['first']==1)),('same',(a.firstbox==c.firstbox)&(a.n>0))]:
   print(m,label,mask.sum(),*[r[mask][['by2','by5','ever','y']].sum().tolist() for r in [c,a]])
