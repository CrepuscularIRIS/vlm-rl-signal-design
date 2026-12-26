from common import *
from pathlib import Path
import json
l=Path(__file__).resolve().parent
p={r['uid']:r for r in json.load(open(l/'../../../ideaspark_run/condition-continue-credit/behavior_testbed/r51_four_state_20261203/panel.json'))}
df=pd.read_csv(l/'testbed_rows.csv')
def norm(b,r):return [v/r[j%2+2] for j,v in enumerate(b)]
def center(b):return [(b[j]+b[j+2])/2 for j in (0,1)]
def contains(t,c):return all(t[j]<=c[j]<=t[j+2] for j in (0,1))
def a(b):return (b[2]-b[0])*(b[3]-b[1])
def overlap(b,t):
 x,y=[max(min(b[j+2],t[j+2])-max(b[j],t[j]),0) for j in (0,1)]
 return x*y
m=df[df.state=='M'].copy()
d=[]
for x in m.itertuples():
 f=p[x.uid];o,b=[r['box'] for r in f['states']['M']]
 t=f['focus']; boxes=json.loads(x.boxes)
 assert overlap(t,b)==0 and len(boxes)==x.n
 cov=[overlap(h,t)/a(t) for h in boxes]
 assert (max(cov or [0])>=.9)==x.ever
 q=[contains(t,center(h)) for h in boxes]
 tf=norm(t,o)
 seq=[norm(h,o) for h in boxes]
 # unchanged sequence of normalized boxes compared with other families' normalized focus windows
 cross=[max([cover(h,norm(v['focus'],v['states']['M'][0]['box'])) for h in seq] or [0])>=.9 for uid,v in p.items() if uid!=x.uid]
 first=boxes[0] if boxes else None
 d.append(dict(uid=x.uid,family=x.family,model=x.model,rep=x.rep,**{f'hit{i}':int(max(cov[:i] or [0])>=.90) for i in range(1,5)},new=x.new,y=x.y,both=x.both,first_center=int(q[0]) if q else 0,any_center=int(any(q)),first_disjoint=int(bool(first) and not overlap(b,first)),first_area=x.first_area,cross=float(np.mean(cross)),first_inter=int(bool(first) and overlap(first,t)>0),any_inter=int(any(cov)),n=x.n))
t=pd.DataFrame(d)
t.to_csv(l/'extra_rows.csv',index=False)
f=t.groupby(['model','uid','family']).sum(numeric_only=True).reset_index()
f.to_csv(l/'by_family.csv',index=False)
g=t.groupby('model').agg({**{c:'sum' for c in ['hit1','hit2','hit3','hit4','first_center','any_center','first_disjoint','first_inter','any_inter']},'first_area':'median','cross':'mean'})
g.to_csv(l/'sensitivity.csv');print(g.round(3).to_string())
for name in ['GLM-5.4','DeepSeek-v4.1-flash']:
 b=f[f.model=='SFT'].set_index('uid').sort_index()
 w=f[f.model==name].set_index('uid').sort_index()
 for j in ['first_center','any_center','hit4','y']:
  print(name,j,(w[j]>b[j]).sum(),(w[j]<b[j]).sum(),np.round(ci(b,(w[j]-b[j])/8),3))
v=pd.read_csv(l/'official_rows.csv')
b=v[v.model=='SFT'].set_index('uid').sort_index()
w=v[v.model=='B51'].set_index('uid').sort_index()
for mask in [(b.n>0)&(w.n>0),(b.n>0)&(w.n>0)&(b.nt==1),(b.n>0)&(w.n>0)&(b.nt>1)]:
 x=b.loc[mask];y=w.loc[mask];print('both-cropped',len(x),x['first'].sum(),y['first'].sum(),ci(x,y['first']-x['first']))
print('all passed')
