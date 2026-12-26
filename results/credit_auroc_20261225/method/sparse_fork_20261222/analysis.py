"""Family-level, disjoint-seed, paired contrasts. Each row index is a different image family."""
import csv,json,math
from collections import Counter
from pathlib import Path
import numpy as np
R=Path('receipts')
def freeze(x):
    return np.asarray(x).round(7).tolist()
def ci(x):
    a=np.asarray(x)
    return freeze([a.mean(),*np.quantile(a[indices(len(a))].mean(1),[.025,.975])])
def indices(n):
    return np.random.default_rng(20261222).integers(n,size=(20000,n))
def loo(x):return (x.sum(1,keepdims=True)-x)/2.
def pair(d,reference,tok):
    test=loo(reference)
    z=50*d*test
    valid=(d!=0)
    a=z.mean(1)
    ref=(valid & (test!=0))
    return dict(lift=ci(a),active=int(valid.sum()),positive=int((d>0).sum()),negative=int((d<0).sum()),
       same=int((z>0).sum()),opposite=int((z<0).sum()),ref_tie=int((valid & (test==0)).sum()),
       informative_families=int(ref.any(1).sum()),drop_best=float((a.sum()-a.max())/(len(a)-1)),
       tokens=float(tok.mean()),assays_per_1k=float(1000*valid.sum()/tok.sum()),
       pp_per_1k=float(1000*a.mean()/tok.mean()),diff_pp=ci(100*reference.mean(1)),
       nonzero_lift=float(z[valid].mean()) if valid.any() else None)
def correlation(x,y):
    return float(np.corrcoef(x.ravel(),y.ravel())[0,1])
def summarise(data):
    out={}
    y={};tokens={}
    def col(m,k):return np.array([[int(x[m,j][k]) for j in range(3)] for x in data])
    for m in 'HPB':
        y[m]=col(m,'Y');tokens[m]=col(m,'tokens')
    old=col('B','old')
    assert np.all(old==old[:,[0]])
    out['n']=len(old)
    out['by_mode']={m:dict(y=float(y[m].mean()),answers=int(y[m].sum()),valid=int(sum(
        x[m,j]['end']=='answer' for x in data for j in range(3))),replica_mixed=int((np.ptp(y[m],1)>0).sum()),
        tokens=float(tokens[m].mean()),calls=float(col(m,'n').mean()),one=int((col(m,'n')==1).sum()),
        same_box=int(col(m,'boxsame').sum()),same_caption=int(col(m,'capsame').sum()),
        prompt=int(col(m,'input').sum()),cached=int(col(m,'cached').sum())) for m in 'HPB'}
    scores={}
    for a,b in ['BH','PH','BP']:
        d=y[a]-y[b]
        s=pair(d,d,tokens[a]+tokens[b])
        meansq=(y[a]*loo(y[a])+y[b]*loo(y[b])).mean(1)-2*y[a].mean(1)*y[b].mean(1)
        # Average over all independent draws across arms. Center against the
        # cross-family product (without self-pairs) so a global preference cannot help.
        mu=d.mean(1)
        other=mu*(mu.sum()-mu)/(len(mu)-1)
        s['all_matchings']=ci(50*meansq)
        s['centered_point']=float(50*(meansq-other).mean())
        s['directional_gain_vs_always_a']=ci(50*(d*loo(d)-d).mean(1))
        s['directional_gain_vs_always_b']=ci(50*(d*loo(d)+d).mean(1))
        s['mean_sq']=float((d*d).mean())
        out[a+b]=s
        scores[a+b]=50*(d*loo(d)).mean(1)
    d=y['B']-y['H']
    out['one']=pair(old-y['H'],d,tokens['H'])
    scores['one']=50*((old-y['H'])*loo(d)).mean(1)
    out['two_minus_one']=ci(scores['BH']-scores['one'])
    out['Y_only']=ci(50*((2*old-1)*d).mean(1))
    out['oldmean']=float(old.mean())
    out['plan_bbox_same']=correlation(y['P']-y['H'],y['B']-y['P'])
    out['plan_bbox_cross']=correlation(y['P']-y['H'],loo(y['B']-y['P']))
    out['plan_bbox_opp']=int((((y['P']-y['H'])*(y['B']-y['P']))<0).sum())
    out['all_equal']=int(((y['P']==y['H'])&(y['P']==y['B'])).sum())
    out['at_least_one_active']=3*len(data)-out['all_equal']
    out['bh_absent_but_components_nonzero']=int(((y['H']==y['B'])&(y['P']!=y['B'])).sum())
    out['split_tokens']=float(sum(tokens.values()).mean())
    return out
def main():
    rows=list(csv.DictReader(open(R/'rows.csv')))
    assert len(rows)==945
    groups={}
    for r in rows:
        groups.setdefault(int(r['i']),{})[r['mode'],int(r['rep'])]=r
    data=[groups[i] for i in range(105)]
    assert len(set(x['B',0]['fam'] for x in data))==105
    out={'all':summarise(data)}
    for key in ['src','old']:
        for k in sorted({x['B',0][key] for x in data}):
            v=[x for x in data if x['B',0][key]==k]
            if len(v)>2:out[key+'_'+k]=summarise(v)
    valid=[x for x in data if all(r['end']=='answer' for r in x.values())]
    if len(valid)!=len(data):out['valid']=summarise(valid)
    with open(R/'pairs.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['i','q','src','old','H','P','B','BH','PH','BP','one'])
        for i,x in enumerate(data):
            r=x['B',0]
            h,p,b=[np.array([int(x[m,j]['Y']) for j in range(3)]) for m in 'HPB']
            w.writerow([i,r['q'],r['src'],r['old'],*[''.join(map(str,a)) for a in [h,p,b]],
              *[50*d.dot(loo(d[None])[0])/3 for d in [b-h,p-h,b-p]],50*(int(r['old'])-h).dot(loo((b-h)[None])[0])/3])
    times={}
    for rank in [0,1]:
        lines=(R/f'run{rank}.log').read_text().splitlines()
        batches=[float(x.split()[-1]) for x in lines if x.startswith('batch ')]
        secs=sum(float(x.split()[4]) for x in lines if x.startswith('round '))
        times[rank]=dict(batches=batches,seconds=sum(batches),inference=secs,records=sum(int(r['i'])%2==rank for r in rows))
    out['timings']=times
    (R/'stats.json').write_text(json.dumps(out,allow_nan=False,indent=2))
    for k,v in out.items():
        if 'BH' in v:print(k,v['n'],{j:v[j]['lift'] for j in ['BH','PH','BP','one']})
if __name__=='__main__':main()
