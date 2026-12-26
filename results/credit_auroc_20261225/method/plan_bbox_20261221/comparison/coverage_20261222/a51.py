from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
sys.path.insert(0,str(root.parent))
from data import z,panel,B,json,present_size
from common import cover,pd,np
from shapely.geometry import box
from shapely.ops import unary_union
dims=json.loads((root/'dims.json').read_text())
meta=pd.read_csv(root.parents[2]/'premise_audit_20261219/trajectories.csv',low_memory=False).query('arm=="A51"').set_index('uid')
assert set(z)==set(meta.index)==set(B)
rows=[];refs=[];events=[]
for u,r in z.items():
 s=r['A51'];n=s['n'];boxes=s['b'];o=meta.loc[u];ims=B[u]['imgs'];W,H=dims[ims[0]]
 assert n==o.crops==len(boxes) and s['y']==o.y and o.benchmark==B[u]['benchmark']
 assert list(present_size(W,H))==s['sizes'][0],(u,W,H,s['sizes'][0])
 assert all(0<=b[0]<b[2]<=W and 0<=b[1]<b[3]<=H for b in boxes)
 area=W*H;union=box(0,0,0,0).buffer(0);added=[]
 for k,b in enumerate(boxes,1):
  a=box(*b);old=union.area;union=union.union(a)
  added.append((union.area-old)/area)
  events.append([u,k,n,s['y'],a.area/area,added[-1],union.area/area])
 q=dict(uid=u,bench=o.benchmark,family=o.family,n=n,y=o.y,primary=o.primary,first=sum(added[:1]),extra=sum(added[1:]),union=union.area/area,new_after5=sum(added[5:]),multi=len(ims)>1)
 rows.append(q)
 if u not in panel:continue
 p=panel[u];ts=p['refs'];assert p['size']==[W,H] and n>0
 cs=np.array([[cover(b,t) for t in ts] for b in boxes])
 hit=np.minimum.accumulate(1-cs,axis=0).max(axis=1)<=.1+1e-12
 first=lambda flags:next((i for i,g in enumerate(flags,1) if g),0)
 seq=[first(cs.max(1)>0),first(cs.max(1)>=.9),first(hit)]
 refs.append(dict(**q,nt=len(ts),any_turn=seq[0],one_turn=seq[1],all_turn=seq[2],max_first=cs[0].max(),min_first=cs[0].min(),max_final=cs.max(),min_final=cs.max(0).min(),joint_min=min(union.intersection(box(*t)).area/box(*t).area for t in ts)))
x=pd.DataFrame(rows);x.to_csv(root/'a51_all.csv',index=False)
w=pd.DataFrame(events,columns=['uid','k','n','y','area','new','union']);w.to_csv(root/'a51_crops.csv',index=False)
r=pd.DataFrame(refs);r.to_csv(root/'a51_official.csv',index=False)
assert (len(x),len(w),x.y.sum(),len(r),r.y.sum(),(r.all_turn==1).sum(),(r.all_turn>0).sum())==(8296,46149,4434,941,490,242,403)
tables=[]
for title,d in [('all',x),('wrong',x[x.y==0]),('correct',x[x.y==1]),('11 crops',x[x.n==11]),('single_image',x[~x.multi]),*x.groupby('bench')]:
 tables.append(dict(scope=title,N=len(d),correct=d.y.sum(),mean_n=d.n.mean(),union_mean=d.union.mean(),union_median=d.union.median(),under_10=(d.union<.1).sum(),under_25=(d.union<.25).sum(),overeq_50=(d.union>=.5).sum(),overeq_90=(d.union>=.9).sum(),first_mean=d['first'].mean(),extra_mean=d.extra.mean()))
def save(name,a):
 d=pd.DataFrame(a);d.to_csv(root/(name+'.csv'),index=False);print(d.round(4).to_string(index=False))
save('a51_area',tables)
tables=[]
for title,d in [('all',r),('wrong',r[r.y==0]),('correct',r[r.y==1]),('no_touch_1',r[r.max_first==0]),('incomplete_1',r[r.all_turn!=1]),('single',r[r.nt==1]),('multi',r[r.nt>1]),*r.groupby('bench')]:
 t=d.all_turn
 tables.append(dict(scope=title,N=len(d),n=d.n.mean(),mean=d.union.mean(),cont=(d.n>=2).sum(),touch1=(d.any_turn==1).sum(),never=(d.any_turn==0).sum(),no_single=(d.one_turn==0).sum(),**{'hit'+str(i):int(t.between(1,i).sum()) for i in (1,2,3,5,11)},joint=(d.joint_min>=.9).sum(),first_y=d.y[t==1].sum(),late_y=d.y[t>1].sum(),miss_y=d.y[t==0].sum(),y=d.y.sum()))
save('a51_target',tables)
e=r.assign(s0=np.select([r.max_first==0,r.max_first<.9,r.min_first<.9],['none','partial','some'],default='all'),s1=np.select([r.max_final==0,r.max_final<.9,r.min_final<.9],['none','partial','some'],default='all'))
save('a51_flow',e.groupby(['s0','s1']).agg(N=('uid','size'),y=('y','sum'),n=('n','mean')).reset_index())
print('depth')
print(w.groupby('k').agg(N=('k','size'),contained=('new',lambda v:(v==0).sum()),mean_extra=('new','mean'),mean_union=('union','mean')).round(4))
print('joint difference',sum((r.joint_min>=.9)&(r.all_turn==0)&(r.y==0)))
print('early initial miss',sum((r.max_first==0)&(r.one_turn>1)&(r.y==1)))
