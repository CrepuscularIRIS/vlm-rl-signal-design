from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
sys.path.insert(0,str(root.parent))
from data import z,panel,fam
from common import cover,pd,ci,np
from shapely.geometry import box
from shapely.ops import unary_union
v=pd.read_csv(root.parent/'official_rows.csv').set_index(['uid','model'])
rows=[]
for u,p in panel.items():
 d={'uid':u,'family':fam(u),'bench':p['bench']}
 for m in ['A51','B51','K']:
  s=z[u][m];o=v.loc[u,m];bs=s['b'];assert len(bs)==o.n and s['y']==o.y and o.family==d['family']
  W,H=p['size']; ar=W*H
  assert all(0<=b[0]<b[2]<=W and 0<=b[1]<b[3]<=H for b in bs)
  targets=p['refs'];a=[box(*b) for b in bs];total=unary_union(a).area
  first=a[0].area if a else 0
  def hit(k):return int(all(any(cover(b,t)>=.9 for b in bs[:k]) for t in targets))
  assert hit(1)==o['first'] and hit(11)==o.ever and len(bs)<=11
  d.update({m+'_'+k:value for k,value in dict(n=o.n,union=total/ar,extra=(total-first)/ar,first=hit(1),hit2=hit(2),hit3=hit(3),hit5=hit(5),ever=hit(11),y=o.y,both=o.y*hit(11),cont=int(o.n>1)).items()})
 rows.append(d)
x=pd.DataFrame(rows);assert len(x)==941
x.to_csv(root/'items.csv',index=False)
out=[]
for tag,g in [('all',x),('neither_first',x[(x.A51_first==0)&(x.B51_first==0)]),('both_first',x[(x.A51_first==1)&(x.B51_first==1)]),*x.groupby('bench')]:
 for key in ['n','union','extra','first','cont','hit2','hit3','hit5','ever','both','y']:
  a=g['A51_'+key];b=g['B51_'+key];delta,lo,hi=ci(g,a-b)
  out.append(dict(scope=tag,N=len(g),families=g.family.nunique(),metric=key,A=a.mean(),B=b.mean(),sumA=a.sum(),sumB=b.sum(),higherA=(a>b).sum(),higherB=(a<b).sum(),diff=delta,low=lo,high=hi))
o=pd.DataFrame(out);o.to_csv(root/'summary.csv',index=False);print(o[:22].round(4).to_string(index=False));print(o.iloc[33:].query('metric in ["y","union","extra","ever"]').round(4).to_string(index=False))
print(x.select_dtypes("number").mean())
