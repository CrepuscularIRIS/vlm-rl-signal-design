from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
r=pd.read_csv(root/'a51_official.csv')
x=pd.read_csv(root/'a51_all.csv')
assert x.family.nunique()==6455
out=[]
for label,sel in [('all',r),('zero_first',r[r.max_first==0]),('wrong',r[r.y==0])]:
 for name,d in [('all',sel),*sel.groupby('bench')]:
  for cutoff in [.5,.75,.9,1.0]:
   out.append(dict(scope=label,bench=name,N=len(d),threshold=cutoff,none=sum(d.max_final==0),touch=sum(d.max_final>0),one=sum(d.max_final>=cutoff),first=sum(d.min_first>=cutoff),all_hit=sum(d.min_final>=cutoff),joint=sum(d.joint_min>=cutoff),late=sum((d.min_first<cutoff)&(d.min_final>=cutoff)),correct_full=d.y[d.min_final>=cutoff].sum(),correct=d.y.sum()))
o=pd.DataFrame(out);o.to_csv(root/'sensitivity.csv',index=False)
print(o[(o.bench=='all')|(o.threshold==.9)].to_string(index=False))
print('late')
m=x[x.n>5]
print(len(m),m.new_after5.mean(),m.new_after5.median(),(m.new_after5==0).sum())
print('11',x[x.n==11].new_after5.mean())
print('num full wrong primary',r[(r.y==0)&(r.all_turn>0)].primary.value_counts())
print('at 5',len(r[r.n>5]),len(r[(r.n>5)&~r.all_turn.between(1,5)]))
print('no_touch_steps')
a=r[r.max_first==0]
print(a.groupby('bench').nt.describe())
print(pd.crosstab(a.bench,a.any_turn))
print('first incomplete',r[(r.all_turn>1)&(r.y==1)].groupby('bench').size())
print('missed after',r[(r.y==0)&(r.all_turn==0)].groupby('bench').size())
print('mid partial',r[(r.y==0)&(r.max_final>0)&(r.all_turn==0)].groupby('bench').size())
