"""Exploratory re-read: Gold vs movement towards a reference region. No policy interaction."""
from pathlib import Path
import json
from common import np,pd,ci
L=Path(__file__).resolve().parent
D=L.parents[2]/'ideaspark_run/condition-continue-credit'
s=pd.read_csv(D/'locate_evidence_20261216/natural.csv')
a=pd.read_csv(L.parents[1]/'recovery_source_20261221/suffix.csv').query('arm=="B16"')
refs=json.loads((D/'depth_how_16_20261215_v1/target_boxes.json').read_text())
r=s.merge(a,left_on=['uid','rep'],right_on=['uid','draw'],suffixes=('','_b'),validate='m:1')
assert len(r)==len(s)==1107 and (r.prefix==r.prefix_b).all() and (r.Y==r.y).all()
def mid(b):return (np.array(b[:2])+b[2:])/2
def point(b,t):return np.linalg.norm(mid(b)-mid(t))
def edge(b,t):return np.linalg.norm([max(0,b[i]-t[i+2],t[i]-b[i+2]) for i in range(2)])
def touch(b,t):return all(max(b[i],t[i])<min(b[i+2],t[i+2]) for i in range(2))
obs=[]
for x in r.itertuples():
 seq=json.loads(x.boxes);b=seq[x.k-1];prev=seq[x.k-2];ts=refs[x.uid]
 assert json.loads(x.box)==b and (x.prev=='miss')==(not any(touch(prev,t) for t in ts))
 if x.prev!='miss':continue
 assert (x.loc=='miss')==(not any(touch(b,t) for t in ts))
 def change(f):return min(f(prev,t) for t in ts)-min(f(b,t) for t in ts)
 obs.append(dict(uid=x.uid,rep=x.rep,sha=x.sha,k=x.k,nt=len(ts),loc=x.loc,prev=prev,box=b,center_gain=change(point),edge_gain=change(edge),raw=x.draw,neutral=x.dneutral,y=x.Y,next_exists=int(x.k<len(seq)),next_touch=int(any(touch(c,t) for c in seq[x.k:x.k+1] for t in ts))))
v=pd.DataFrame(obs);assert len(v)==206
v.to_csv(L/'direction_rows.csv',index=False)
def auc(g,k,flag):
 x=g[k].values
 h=flag.values.astype(bool)
 f,ix=np.unique(g.sha,return_inverse=True)
 z=np.eye(len(f))[ix]
 p=z[h];n=z[~h]
 mat=p.T@((1+np.sign(x[h,None]-x[None,~h]))/2)@n
 def ratio(w):
  u=(w*(w@mat)).sum(1);d=(w@p.sum(0))*(w@n.sum(0))
  return np.divide(u,d,out=np.full(u.shape,np.nan),where=d>0)
 weights=np.random.default_rng(20261221).multinomial(len(f),np.ones(len(f))/len(f),10000)
 boots=ratio(weights)
 return [ratio(np.ones((1,len(f))))[0],*np.nanquantile(boots,[.025,.975]),np.isfinite(boots).sum()]
out=[]
for tag,g in [('all',v),('single',v[v.nt==1])]:
 for key,h in [('touch',g),('center_gain',g[g['loc']=='miss']),('edge_gain',g[g['loc']=='miss'])]:
  pos=h['loc']!='miss' if key=='touch' else h[key]>0
  print(tag,key,len(h),h.sha.nunique(),pos.sum())
  for k in ['raw','neutral']:
   out.append([tag,key,k,len(h),h.sha.nunique(),pos.sum(),*auc(h,k,pos)])
  print(h.groupby(pos).agg(n=('uid','size'),raw=('raw','median'),neutral=('neutral','median'),rup=('raw',lambda a:(a>.05).sum()),nup=('neutral',lambda a:(a>.05).sum()),more=('next_exists','sum'),next_touch=('next_touch','sum'),y=('y','sum')).round(4))
results=pd.DataFrame(out,columns='sample label score n families positives auc lo hi valid'.split())
results.to_csv(L/'direction.csv',index=False)
print(results.round(3).to_string(index=False))
f=v[(v['loc']=='miss') & (v.next_exists==1)]
print('future',len(f),f.sha.nunique(),f.next_touch.sum(),[(k,auc(f,k,f.next_touch)) for k in ['raw','neutral']])
# separate a translated window from resizing. Use actual centers. No boundary clamping.
def translated(t):
 a,b=t
 delta=np.tile(mid(b)-mid(a),2)
 return np.array(a)+delta
v['shift_touch']=[any(touch(translated((x.prev,x.box)),t) for t in refs[x.uid]) for x in v.itertuples()]
print('shift only',pd.crosstab(v.shift_touch,v['loc']))
print('shift only auc',[(k,auc(v,k,v.shift_touch)) for k in ['raw','neutral']])
v.to_csv(L/'direction_rows.csv',index=False)
panel={r['uid']:r for r in json.load(open(D/'behavior_testbed/r51_four_state_20261203/panel.json'))}
test=pd.read_csv(L/'testbed_rows.csv').query("state=='M'")
measures=[]
for x in test.itertuples():
 t=json.loads(x.focus);boxes=json.loads(x.boxes);b=panel[x.uid]['states']['M'][1]['box']
 assert not touch(b,t)
 shifts=[touch(translated((b,c)),t) for c in boxes]
 measures.append(dict(uid=x.uid,family=x.family,model=x.model,rep=x.rep,new=x.new,first_touch=int(any(touch(c,t) for c in boxes[:1])),shift1=int(any(shifts[:1])),shift2=int(any(shifts[:2])),shift4=int(any(shifts)),shift_y=int(any(shifts))*x.y,y=x.y))
z=pd.DataFrame(measures)
z.to_csv(L/'direction_m.csv',index=False)
stats=z.groupby('model').sum(numeric_only=True).drop(columns='rep')
assert (z.groupby('model').size()==96).all()
print(stats.to_string())
ds=[]
for name in ['GLM-5.4','DeepSeek-v4.1-flash']:
 a=z.query("model==@name").groupby('family').mean(numeric_only=True)
 b=z.query("model=='Standard'").groupby('family').mean(numeric_only=True)
 for k in ['shift1','shift2','shift4']:
  ds.append([name,k,*ci(a.reset_index(),a[k]-b[k])])
print(pd.DataFrame(ds,columns="api k diff lo hi".split()).round(4).to_string(index=False))
