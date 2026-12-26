import pandas as pd
a=pd.read_csv('trajectories.csv',low_memory=False);g=pd.read_csv('geometry.csv')
r=g.merge(a[['uid','arm','primary','dual','post','family','flag','counter','other']],on=['uid','arm'],validate='1:1')
assert len(r)==941*3
r['covered90']=r.min_each.ge(.9)
r['missing1']=r.min_each.eq(0)
r['complete']=r.min_each.eq(1)
r['union90']=r.min_union.ge(.9)
r['miss_all']=r.hit.eq('miss')
r['nocrop']=r.n.eq(0)
r['detail90']=r.covered90&r.min_px.ge(64)
r.to_csv('geometry_labels.csv',index=False)
w=r[(r.end=='answer')&(r.y==0)]
tabs=[]
for name,d in [('all',w),('dual',w[w.dual==1]),('success',r[r.y==1])]+[(k,w[w.primary==k]) for k in 'VBNRSU']:
 t=d.groupby('arm')[['missing1','complete','covered90','union90','miss_all','nocrop','detail90','dual','post']].sum()
 t.insert(0,'total',d.groupby('arm').size());t.insert(0,'group',name);tabs.append(t)
s=pd.concat(tabs);s.to_csv('ref_summary.csv');print(s.head(18).to_string())
print(pd.crosstab(w.bench,w.primary))
print(pd.crosstab(a[a.wrong>0].primary,a[a.wrong>0].dual))
