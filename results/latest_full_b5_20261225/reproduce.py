"""Recompute the Full / Latest paired comparison. Python 3.10+, pandas and numpy."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parent
arms=['A','B','I','D','PD']
df=pd.read_csv(root/'paired.csv.gz')
assert len(df)==41480 and df.item.nunique()==8296
assert not df.duplicated(['arm','item']).any() and df.groupby('item').family.nunique().max()==1
assert df.groupby('item').bench.nunique().max()==1 and df.bench.nunique()==9
assert set(df.arm)==set(arms)
for name in ['base','new']:
    assert df[name+'_crops'].between(0,5).all() and df[name+'_gen'].between(0,8192).all()
    assert df[name+'_y'].isin([0,1]).all()
assert df.exposed.eq(df.hidden_requests.gt(0)).all()
shards=pd.read_csv(root/'shards.csv')
assert len(shards)==385 and shards.groupby('arm').n.sum().eq(8296).all()
df['delta']=df.new_y-df.base_y
prior=root.parent/'positive_delay_b5_20261225'/'paired.csv'
if prior.exists():
    ref=pd.read_csv(prior)
    for a in arms:
        s=df[df.arm==a].sort_values('item')
        assert np.array_equal(ref.benchmark,s.bench)
        for dst,src in [('correct','y'),('crops','crops'),('end','end'),('gen_tokens','gen')]:
            assert np.array_equal(ref[a.replace('PD','P')+'_'+dst],s['base_'+src])

def check(name,rows):
    value=pd.DataFrame(rows).reset_index(drop=True)
    path=root/(name+'.csv')
    if '--export' in sys.argv:
        value.to_csv(path,index=False,float_format='%.9f')
    pd.testing.assert_frame_equal(value,pd.read_csv(path),check_dtype=False,atol=1e-8,rtol=1e-8)
    print(name,len(value),'OK')

def scores(x):
    r=dict(n=len(x),wins=sum(x.delta>0),losses=sum(x.delta<0),net=x.delta.sum())
    for side,label in [('base','full'),('new','latest')]:
        get=lambda k:x[side+'_'+k]
        for k,v in dict(correct=get('y').sum(),micro_pct=100*get('y').mean(),
            macro_pct=100*get('y').groupby(x.bench).mean().mean(),crops=get('crops').mean(),
            cap5=sum(get('crops')==5),prompt=get('prompt').mean(),gen=get('gen').mean(),
            no_answer=sum(get('end')!='answer'),truncated=get('trunc').sum()).items():
            r[label+'_'+k]=v
    r['delta_pp']=r['latest_macro_pct']-r['full_macro_pct']
    r['input_change_pct']=100*(r['latest_prompt']/r['full_prompt']-1)
    return r

# Paired within-benchmark bootstrap. A draw shares its family multiplicities across arms.
rng=np.random.default_rng(20261225)
draws=np.zeros((10000,len(arms)+2))
point=[]
for bench,x in df.groupby('bench'):
    y=x.pivot(index=['family','item'],columns='arm',values='delta')[arms]
    for view in ['base','new']:
        z=x.pivot(index=['family','item'],columns='arm',values=view+'_y')
        y[view]=z.PD-z.A
    point.append(y.mean().values)
    groups=y.groupby('family')
    diffs=groups.sum().values
    count=groups.size().values
    for start in range(0,len(draws),200):
        ix=rng.integers(len(diffs),size=(200,len(diffs)))
        draws[start:start+200]+=diffs[ix].sum(axis=1)/count[ix].sum(axis=1)[:,None]
draws*=100/9
point=np.mean(point,axis=0)*100
ci=lambda z:dict(lo_pp=np.percentile(z,2.5),hi_pp=np.percentile(z,97.5))
summary=[]; benches=[]
for j,a in enumerate(arms):
    x=df[df.arm==a]
    m=scores(x)
    assert np.isclose(m['delta_pp'],point[j])
    summary.append(dict(arm=a,**m,**ci(draws[:,j]),exposed=x.exposed.sum(),matched=x.matched.sum()))
    for b,s in x.groupby('bench'):
        benches.append(dict(arm=a,bench=b,**scores(s)))
check('summary',summary)
check('bench',benches)
contrasts=[]
for title,i,j in [('PD-A Full',5,None),('PD-A Latest',6,None),('PD-A change',6,5),
                  ('D-I change',3,2),('PD-I change',4,2),('D-B change',3,1)]:
    contrasts.append(dict(contrast=title,delta_pp=point[i]-(point[j] if j is not None else 0),
        **ci(draws[:,i]-(draws[:,j] if j is not None else 0))))
check('contrasts',contrasts)

# Matched prefixes use the same model, question, first two request texts and executed boxes.
p=df[df.matched==1]
g=pd.read_csv(root/'third_crop.csv.gz')
ids=['arm','item','family','bench']
assert len(p)==10190 and len(g)==7480
assert set(map(tuple,g[ids].values))==set(map(tuple,p[(p.base_crops>=3)&(p.new_crops>=3)][ids].values))
parts=['ex1','ex2','shared','outside']
for k in ['f','l']:
    assert np.allclose(g[[k+'_'+t for t in parts]].sum(axis=1),1)
geo=[]
for arm,x in [('all',g),('separate',g[g.iou12<.1]),*g.groupby('arm')]:
    for k in parts:
        f=x['f_'+k]; l=x['l_'+k]
        row=dict(arm=arm,part=k,n=len(x),full_pct=100*f.mean(),latest_pct=100*l.mean(),delta_pp=100*(l-f).mean())
        if arm in ('all','separate'):
            rng=np.random.default_rng(25)
            groups=(l-f).groupby(x.family)
            n=groups.size().values; total=groups.sum().values
            draws=[]
            for _ in range(40):
                idx=rng.integers(0,len(n),size=(125,len(n)))
                draws.extend(100*total[idx].sum(axis=1)/n[idx].sum(axis=1))
            row.update(ci(draws))
        geo.append(row)
check('geometry',geo)
print('Both views verified. Totals by view')
print(df[['base_prompt','new_prompt','base_gen','new_gen','exposed','hidden_mentions','old_source']].sum())
print('Matched prefix crop thresholds',[(j,sum(p.base_crops>=j),sum(p.new_crops>=j)) for j in (3,4,5)])
