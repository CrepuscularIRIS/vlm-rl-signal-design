"""Rebuild aggregate tables from the anonymous item panel. No inference required."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
cfg = json.loads((ROOT/'provenance.json').read_text())
models, modes = cfg['models'], cfg['conditions']
arms = [(m,v) for m in models for v in modes]
bench = list(cfg['counts'])
B = 5000
rng = np.random.default_rng(251225)
df = pd.read_csv(ROOT/'paired.csv.gz', keep_default_na=False)
shards = pd.read_csv(ROOT/'shards.csv')
assert len(df)==cfg['total'] and df.reuse.sum()==cfg['reused']
assert not df.duplicated(['item','model','mode']).any()
keys = ['model','mode','bench','reuse']
assert df.groupby(keys).size().equals(shards.groupby(keys).n.sum())
assert df.groupby('item')[['bench','family','images','missing_ref']].nunique().max().max()==1
assert df.crops.between(0,5).all() and df.correct.isin([0,1]).all()
assert (df.prefix_id.gt(0)==df.exposed_turns.gt(0)).all()
def save(name, rows):
    pd.DataFrame(rows).to_csv(ROOT/(name+'.csv'),index=False,float_format='%.6f')

data = {k:g.set_index('item').sort_index() for k,g in df.groupby(['model','mode'])}
meta = data[arms[0]]
assert len(data)==20 and all(data[k].index.equals(meta.index) for k in arms)
assert meta.bench.value_counts().to_dict()==cfg['counts']
def score(g, col='correct'):
    return dict(n=len(g),hits=g[col].sum(),micro=100*g[col].mean(),
                macro=100*g.groupby('bench')[col].mean().mean(),crops=g.crops.mean())

def stats(g):
    z=score(g)
    z.pop('macro')
    return dict(**z, families=g.family.nunique(),crop_total=g.crops.sum(),
                zero=g.crops.eq(0).sum(),cap5=g.crops.eq(5).sum(),
                exposed=g.exposed_turns.gt(0).sum(),invalid=g.end.eq('invalid').sum(),
                ref_error=g.ref_error.sum(),truncated=g.end.eq('truncated').sum(),
                budget_no_answer=g.end.eq('budget_no_answer').sum(),no_strict_answer=g.valid.eq(0).sum(),
                unclean=g.clean.eq(0).sum(),strict_hits=g.strict.sum(),
                prompt_mean=g.prompt.mean(),gen_mean=g.gen.mean(),reused=g.reuse.sum())

totals, bybench, sensitivity, blink = [],[],[],[]
for m,v in arms:
    g=data[m,v]
    key=dict(model=m,mode=v)
    totals.append(dict(**key,**stats(g),macro=score(g)['macro']))
    for b in bench:
        bybench.append(dict(**key,bench=b,**stats(g[g.bench==b])))
    for label,subset,col in [('no_blink',g[g.bench!='blink'],'correct'),
                             ('single_image_blink_plus_8',g[(g.bench!='blink')|(g.images==1)],'correct'),
                             ('mmstar_available_only',g[g.missing_ref==0],'correct'),
                             ('all_project_strict',g,'strict')]:
        sensitivity.append(dict(**key,scope=label,**score(subset,col)))
    for num,part in g[g.bench=='blink'].groupby('images'):
        blink.append(dict(**key,images=num,**stats(part),ref_before_turn3=((part.ref_error==1)&(part.invalid_turn<=2)).sum()))
save('summary',totals)
save('benchmarks',bybench)
save('sensitivity',sensitivity)
save('blink',blink)

# Joint resampling preserves all 20 paired outcomes. Family counts stay fixed
# within benchmarks, item counts fluctuate with cluster sizes.
K=len(arms)
X=np.column_stack([data[a][col] for col in ['correct','crops'] for a in arms]+[np.ones(len(meta))])
pool=np.zeros((B+1,2*K+1))
macro=np.zeros((B+1,K))
for b in bench:
    mask=meta.bench.eq(b).to_numpy()
    ids,names=pd.factorize(meta.family[mask])
    nf=len(names)
    fam=np.zeros((nf,X.shape[1]))
    np.add.at(fam,ids,X[mask])
    agg=np.empty_like(pool)
    agg[0]=fam.sum(0)
    for start in range(1,B+1,100):
        n=min(100,B+1-start)
        idx=rng.integers(0,nf,(n,nf))+nf*np.arange(n)[:,None]
        weights=np.bincount(idx.ravel(),minlength=n*nf).reshape(n,nf)
        agg[start:start+n]=weights@fam
    if b=="blink":
        blink_agg=agg.copy()
    pool+=agg
    macro+=100*agg[:,:K]/agg[:,[-1]]/len(bench)
micro=100*pool[:,:K]/pool[:,[-1]]
crop=pool[:,K:2*K]/pool[:,[-1]]
for name,values in [('micro',micro),('macro',macro),('crops',crop)]:
    assert np.allclose(values[0],[z[name] for z in totals],atol=1e-10)

rest=pool-blink_agg
rest_micro=100*rest[:,:K]/rest[:,[-1]]
rest_macro=(len(bench)*macro-100*blink_agg[:,:K]/blink_agg[:,[-1]])/(len(bench)-1)
def contrast(w):
    result={}
    for key,array in [('micro_pp',micro),('macro_pp',macro),('crops',crop),('no_blink_micro_pp',rest_micro),('no_blink_macro_pp',rest_macro)]:
        diff=np.round(array@w,11)
        result[key]=diff[0]
        result[key+'_lo'],result[key+'_hi']=np.quantile(diff[1:],[.025,.975])
    return result

def compare(p,q,t):
    d=p.correct-q.correct
    wins,losses=d.gt(0),d.lt(0)
    return dict(**t,n=len(d),wins=wins.sum(),losses=losses.sum(),net=d.sum(),
                both_right=(p.correct*q.correct).sum(),both_wrong=((1-p.correct)*(1-q.correct)).sum(),
                net_when_either_unparsed=d[(p.valid==0)|(q.valid==0)].sum(),
                net_when_either_ref_error=d[(p.ref_error==1)|(q.ref_error==1)].sum(),
                delta_hits_pp=100*d.mean(),delta_crops=(p.crops-q.crops).mean())

pairs,detail,prefix,factors=[],[],[],[]
def basis(a):
    return np.eye(K)[arms.index(a)]
def pair(a,b):
    p,q=data[a],data[b]
    key=dict(target=a[0]+'_'+a[1],base=b[0]+'_'+b[1])
    pairs.append({**compare(p,q,key),**contrast(basis(a)-basis(b))})
    for label in bench+['no_blink']:
        sel=meta.bench.eq(label) if label!='no_blink' else meta.bench.ne('blink')
        detail.append(compare(p[sel],q[sel],dict(**key,bench=label)))
    if a[0]==b[0]:
        same=(p.prefix_id==q.prefix_id)
        for label,sel in [('same_2',same&(p.prefix_id>0)),('neither_exposed',same&(p.prefix_id==0)),
                          ('different_2',~same&(p.prefix_id>0)&(q.prefix_id>0)),
                          ('one_exposed',~same&((p.prefix_id==0)|(q.prefix_id==0)))]:
            if sel.any():
                prefix.append(compare(p[sel],q[sel],dict(**key,subset=label)))

effects={}
for m in models:
    for i,j in [(1,0),(2,0),(3,0),(3,2),(3,1),(2,1)]:
        pair((m,modes[i]),(m,modes[j]))
    f,h,l,r=[basis((m,v)) for v in modes]
    effects[m]={'mask_full':h-f,'latest_visible':l-f,'both_vs_full':r-f,
                'mask_mean':(h-f+r-l)/2,'latest_mean':(l-f+r-h)/2,'interaction':(r-l)-(h-f)}
for v in modes:
    for i in range(1,len(models)):
        for j in range(i):
            pair((models[i],v),(models[j],v))
for m in models+['equal_weight']:
    for label in effects[models[0]]:
        w=np.mean([effects[k][label] for k in models],axis=0) if m=='equal_weight' else effects[m][label]
        factors.append(dict(model=m,effect=label,**contrast(w)))
save('pairs',pairs)
save('pairs_by_bench',detail)
save('prefix',prefix)
save('effects',factors)
print('Verified',len(df),'rows,',len(shards),'shards,',meta.family.nunique(),'within-benchmark families,',len(pairs),'contrasts.')
