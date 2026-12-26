from bench import *
panel={c['uid']:c for c in json.load(open(L/'panel.json'))}
def coverage(f,b):
 a,c,x,y=f;l,t,r,h=b
 return max(0,min(x,r)-max(a,l))*max(0,min(h,y)-max(t,c))/((x-a)*(y-c))
out=[]
def record(m,row,boxes):
 u=row['uid'];q=panel[u]
 assert coverage(q['focus'],q['states']['M'][1]['box'])==0
 cs=[coverage(q['focus'],b) for b in boxes]
 out.append([m,u,row['rep'],row['Y'],len(cs),cs[0] if cs else 0,max([0]+cs),json.dumps(boxes)])
for (m,u,s,k),row in api.items():
 if s=='M':
  assert row['initial_sha']==[v['sha256'] for v in panel[u]['states'][s]]
  record(m,row,[x['actual_box'] for x in row['turns'] if x['status']=='crop'])
for m in ['SFT','GRPO']:
 for row in map(json.loads,open(L/(m+'.jsonl'))):
  if row['arm']=='M':
   assert list(row['views'][1]['box'])==panel[row['uid']]['states']['M'][1]['box']
   record(m,row,[v['box'] for v in row['views'][2:]])
d=pd.DataFrame(out,columns='model uid rep y n first best boxes'.split())
d=d.merge(t[t.state=='M'][['model','uid','rep','y','n','common']],validate='1:1')
assert len(d)==384
d.to_csv('views.csv',index=False)
o=[]
for name,q in [('all',d),('common',d[d.common])]:
 for model,x in q.groupby('model'):
  for thresh in [.25,.5,.75,.9]:
   p=x.best>=thresh
   o.append([name,model,thresh,len(x),sum(x['first']>=thresh),sum(p),sum(x.y[p]),sum(x.y[~p]),sum(x.best==0),sum(x.n==0)])
e=pd.DataFrame(o,columns='sample model level count first best right_after right_without zero nocrop'.split())
e.to_csv('view_stats.csv',index=False)
print(e[e['sample']=='all'].to_string(index=False))
out=[]
for x in d.itertuples():
 v=panel[x.uid]
 _,_,w,h=v['states']['M'][0]['box']
 f=v['focus']
 for k,b in enumerate(json.loads(x.boxes)):
  area=(b[2]-b[0])*(b[3]-b[1])/(w*h)
  assert 0<area<=1
  out.append([x.model,x.uid,x.rep,k+1,area,coverage(f,b),x.y])
c=pd.DataFrame(out,columns='model uid rep k fraction cover y'.split())
c.to_csv('box_size.csv',index=False)
rows=[]
for m,x in c.groupby('model'):
 a=x[x.k==1]
 for z in [.1,.25,.5,1.]:
  num=(x[(x.fraction<=z)&(x.cover>=.5)]).groupby(['uid','rep']).ngroups
  rows.append([m,len(a),a.fraction.median(),x.fraction.median(),z,num])
pd.DataFrame(rows,columns='model first_calls first_median median cap paths'.split()).to_csv('area_control.csv',index=False)
