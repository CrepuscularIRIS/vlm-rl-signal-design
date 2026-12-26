import json,csv
import numpy as np
from collections import Counter
from train import train,base

def ci(x,vals):
    v=vals[np.isfinite(vals)]
    return [float(x),*np.quantile(v,[.025,.975])] if len(v) and np.isfinite(x) else None

def evaluate(ix,d,m,family,source,uid,contrasts):
    # d contains one list of Bernoulli outcomes per state. Average draws, states, then families.
    t=np.array([np.mean(v) for v in d])
    fam,inv,cnt=np.unique(family[ix],return_inverse=True,return_counts=True)
    n=len(fam)
    A=(inv[None,:]==np.arange(n)[:,None])/cnt[:,None]
    bs=np.random.default_rng(20261218).integers(n,size=(10000,n))
    mult=np.zeros((10000,n))
    np.add.at(mult,(np.arange(10000)[:,None],bs),1)
    src=source[ix]; same=src[:,None]==src[None,:]
    comp=t[:,None]*(1-t)[None,:]
    denom=A@comp@A.T
    den_boot=((mult@denom)*mult).sum(1)
    same_q=(uid[ix,None]==uid[None,ix])&~np.eye(len(ix),dtype=bool)
    pairs=comp*same_q
    valid=(A@pairs.sum(1))>0
    out=dict(states=len(ix),draws=sum(map(len,d)),families=n,rate=(A@t).mean(),
             sources=dict(Counter(map(str,src))),source_weight={s:(A@(src==s)).mean() for s in sorted(set(src))},
             informative_families=int(valid.sum()),discordant_pairs=pairs.sum(),metrics={},diff={})
    losses={}
    for name,p in m.items():
        assert len(p)==len(ix) and np.all((0<=p)&(p<=1))
        wins=.5+.5*np.sign(p[:,None]-p[None,:])
        num=A@(wins*comp)@A.T
        num_boot=((mult@num)*mult).sum(1)
        within=(A@(wins*pairs).sum(1))[valid]/(A@pairs.sum(1))[valid]
        sm=A@(comp*same)@A.T
        avg=A@p
        loss=A@((p-t)**2+t*(1-t))
        losses[name]=loss
        with np.errstate(invalid='ignore',divide='ignore'):
            out['metrics'][name]=dict(auc=ci(num.sum()/denom.sum(),num_boot/den_boot),
                within_src=float((A@(wins*comp*same)@A.T).sum()/sm.sum()) if sm.sum() else None,
                within_question=ci(within.mean(),(mult[:,valid]@within)/mult[:,valid].sum(1)) if len(within) else None,
                brier=ci(loss.mean(),mult@loss/n),mse=(A@((p-t)**2)).mean(),pred=avg.mean())
    for k,b in contrasts:
        delta=losses[k]-losses[b]
        out['diff'][k+'-'+b]=ci(delta.mean(),mult@delta/n)
    return out

def run():
    a,y,P,aux,stats=train()
    fam,src,uid=[np.array([r[k] for r in a]) for k in ['family','bench','uid']]
    res=dict(train=stats,tests={})
    rows=[]
    for tag in ['natural','SG16','SFT','A','B']:
        data={}
        for i,r in enumerate(a):
            if not (r['split']=='natural' if tag=='natural' else r['split']=='panel' and r['readout']==tag):continue
            vals=y[i]['draws'] or [[y[i]['N'],y[i]['Y']]]
            assert len(vals)==(1 if tag=='natural' else 8)
            cont=[(n,w) for n,w in vals if n>0]
            if cont:
                assert all(1<=n<=4 and w in (0,1) for n,w in cont)
                data[i]=cont
                rows.append(dict(key=r['key'],family=r['family'],source=r['bench'],draws=len(cont),
                            correct=sum(w for n,w in cont),long_draws=sum(n>=3 for n,w in cont),
                            long_correct=sum(w for n,w in cont if n>=3),
                            **{k:p[i] for k,p in P.items()},**{k:p[i] for k,(p,*_) in aux.items()}))
        result=res['tests'][tag]={}
        for group in ['all','forecast','observed']:
            cut=3 if group=='observed' else 1
            ix=np.array([i for i,v in data.items() if max(n for n,w in v)>=cut and (group!='forecast' or P['horizon'][i]>=2.5)])
            d=[[w for n,w in data[i] if n>=cut] for i in ix]
            models={k:p[ix] for k,p in P.items() if k not in ('horizon','given_long','long_mean')}
            c=[('F','mean'),('F','L'),('LH','L'),('F','G'),('base','G'),('stack','base'),('stack','mean'),('G','mean')]
            if group=='observed':
                models.update({k:P[k][ix] for k in ['given_long','long_mean']})
                c.extend([('given_long',k) for k in ['long_mean','F','base']])
            result[group]=evaluate(ix,d,models,fam,src,uid,c)
        if tag not in ['natural','SG16']:continue
        ix=np.array(list(data))
        for target,(est,length,rate,prev) in aux.items():
            def event(n,w):
                if target.startswith('by'):return int(w and n<=int(target[-1]))
                return int(n>=3 and (target=='long' or w==int(target=='long_success')))
            d=[[event(n,w) for n,w in data[i]] for i in ix]
            by=P['F'] if target!='long_failure' else 1-P['F']
            models=dict(head=est[ix],mean=np.full(len(ix),rate),length=length[ix]*prev,
                        product=length[ix]*by[ix])
            if target=='long':models['product']=models['head']
            result[target]=evaluate(ix,d,models,fam,src,uid,[('head',k) for k in ['mean','length','product']]+[('product','length')])
    with (base/'rows.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (base/'metrics.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
