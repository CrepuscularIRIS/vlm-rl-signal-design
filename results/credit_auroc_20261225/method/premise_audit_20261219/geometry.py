from audit import *
import csv,pandas as pd
aid=C/'evidence_acquisition_readout_audit_20261204'
refs={x['uid']:x for x in map(json.loads,open(aid/'ROWS.jsonl')) if x['scope']=='B11' and x['model']=='Standard'}
assert len(refs)==941
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def inter(a,b):return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]
def union_area(rs):
 rs=[r for r in rs if area(r)>0]
 xs=sorted({x for r in rs for x in (r[0],r[2])});a=0
 for l,r in zip(xs,xs[1:]):
  ys=sorted((q[1],q[3]) for q in rs if q[0]<r and q[2]>l);n=0;end=None
  for y,z in ys:
   if end is None:n+=z-y;end=z
   elif z>end:n+=z-max(end,y);end=z
  a+=(r-l)*n
 return a
def classify(x,ref):
 bs=x['b'];gs=ref['refs'];assert gs
 vals=[[area(inter(b,g))/area(g) for b in bs] for g in gs]
 mx=[max([0]+z) for z in vals]
 un=[union_area([inter(b,g) for b in bs])/area(g) for g in gs]
 dims=[min(g[2]-g[0],g[3]-g[1]) for g in gs]
 pixels=[max([0]+[dims[i]*min(w/(b[2]-b[0]),h/(b[3]-b[1])) for b,p,(w,h) in zip(bs,z,x['sizes'][1:],strict=True) if p>=.9]) for i,z in enumerate(vals)]
 return dict(nref=len(gs),min_each=min(mx),max_each=max(mx),min_union=min(un),min_px=min(pixels),hit='no_crop' if not bs else 'miss' if max(mx)==0 else 'full' if min(mx)==1 else 'union_only' if min(un)==1 else 'partial')
def main():
 rows=[]
 for u,ref in refs.items():
  assert ref['source']==Q[u]['images'][0] and ref['benchmark']==Q[u]['benchmark']
  with Image.open(paths[B[u]['imgs'][0]]) as im:assert list(im.size)==ref['image_size']
  c=classify({'b':ref['boxes'],'sizes':[[1,1]]*(1+len(ref['boxes']))},ref)
  assert c['min_each']==ref['min_max'] and c['min_union']==ref['min_union']
  for m,x in D[u].items():
   rows.append(dict(uid=u,arm=m,bench=Q[u]['benchmark'],y=x['y'],n=x['n'],end=x['end'],**classify(x,ref)))
 z=pd.DataFrame(rows);z.to_csv('geometry.csv',index=False)
 w=z[(z.y==0)&(z.end=='answer')]
 print(pd.crosstab([w.arm,w.bench],w.hit))
 print(w.groupby('arm')[['min_each','min_union']].agg(lambda a:sum(a>=.9)))
 print(pd.crosstab(z.arm,z.hit,values=z.y,aggfunc='mean'))
if __name__=='__main__':main()
