"""Use frozen SG16 replay and the earlier two-slot archive. Keep evaluation rows out of all fits."""
import csv,gzip,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.special import softmax
from horizon import predict
base=Path(__file__).resolve().parent
bank=base.parent/'state_bank_20261218/bank'
ref=base.parent/'horizon_check_20261218'
archive=base.parents[1]/'ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/review16/raw/rollouts.jsonl.gz'
def load(k):return [json.loads(s) for s in (bank/(k+'.jsonl')).open()]
state,label=map(load,['state','labels'])
with np.load(bank/'hidden.npz') as z:
    H=z['H'].astype(float)
    assert z['key'].tolist()==[x['key'] for x in label]==[x['key'] for x in state]
def fit(x,y,fam):
    x=np.asarray(x,dtype=float);y=np.asarray(y,float)
    cnt=Counter(fam)
    w=np.array([1/cnt[k] for k in fam])
    s=StandardScaler().fit(x,sample_weight=w)
    scale=s.scale_*np.sqrt(np.average(np.sum(s.transform(x)**2,axis=1),weights=w))
    w0=Ridge(alpha=1.,solver='cholesky').fit((x-s.mean_)/scale,y,sample_weight=w)
    coef=w0.coef_/scale
    return np.r_[w0.intercept_-coef@s.mean_,coef],np.average(y,weights=w)
def score(x,w,limits):
    return np.clip(np.asarray(x,dtype=float)@w[1:]+w[0],*limits)
def metrics(target,models,fam):
    f,inv=np.unique(fam,return_inverse=True)
    b=np.random.default_rng(20261218).integers(len(f),size=(10000,len(f)))
    def grouped(v):return np.bincount(inv,weights=v)/np.bincount(inv)
    def ci(v):return np.array([v.mean(),*np.quantile(v[b].mean(1),[.025,.975])]).tolist()
    err={k:grouped((val-target)**2) for k,val in models.items()}
    out=dict(n=len(target),families=len(f),truth=grouped(target).mean(),
             means={k:grouped(v).mean() for k,v in models.items()},mse={k:e.mean() for k,e in err.items()},
             diff={k:ci(err['g8']-v) for k,v in err.items() if k!='g8'})
    print(len(target),len(f),'MSE',{k:round(v,5) for k,v in out['mse'].items()},'g8-g2',np.round(out['diff']['g2'],5))
    return out
old=[i for i,x in enumerate(state) if x['split']=='fit' and label[i]['N']>0]
assert len(old)==347
x2=H[old];n2=[label[i]['N'] for i in old];f2=[state[i]['family'] for i in old]
w2,_=fit(x2,n2,f2)
assert np.allclose(w2,np.load(ref/'more_cost_H.npy'),rtol=1e-9,atol=1e-10)
def main():
    assert (base/'exit_code').read_text().strip()=='0'
    saved=defaultdict(list)
    for tag,step,uid,yy,n,*_ in map(json.loads,gzip.open(archive)):
        if tag=='SG16' and step in (15,16):saved[uid].append(n)
    roots={};extra=[];timings=[];seen=set()
    for i in range(4):
        assert 'frozen True' in (base/f'out{i}.log').read_text()
        with np.load(base/f'r{i}.npz') as z:
            timings.append(dict(seconds=float(z['seconds']),peakGiB=float(z['peak'])/2**30,drops=json.loads(str(z['drops']))))
            for r,h in zip(json.loads(str(z['meta'])),z['h'],strict=True):
                u=r['uid'];j=r['i']
                assert np.isfinite(h).all() and h.shape==(2560,) and (u,j) not in seen
                seen.add((u,j))
                if j==-1:roots[u]=(r,h)
                else:
                    assert r['step']<17 and 2<=j<8 and r['counts'][j]>1 and r['counts']==roots[u][0]['counts']
                    extra.append((r,h))
    assert len(roots)==576
    train=[];val=[]
    for u,(r,h) in roots.items():
        if r['step']==17:val.append(u)
        else:
            assert sorted(r['counts'])==sorted(saved[u])
            train.append(u)
    assert len(train)==len(saved)==512 and len(val)==64
    for x,v in zip(state,label):
        if x['split']=='panel':continue
        r=roots[x['uid']][0]
        assert r['family']==x['family'] and r['step']==x['step'] and r['counts'][x['sample']]==1+v['N']
    hold={r['family'] for r in state if r['split']!='fit'}|{roots[u][0]['family'] for u in val}
    excluded=[u for u in train if roots[u][0]['family'] in hold]
    train=[u for u in train if u not in excluded]
    extra=[(r,h) for r,h in extra if r['family'] not in hold]
    assert not set(f2)&hold
    print('train and heldout root',len(train),len(val),'excluded',excluded)
    fam=lambda us:[roots[u][0]['family'] for u in us]
    X=lambda us:np.stack([roots[u][1] for u in us]).astype(float)
    L=lambda us:np.stack([roots[u][0]['lp'] for u in us])
    N=lambda us:np.stack([roots[u][0]['counts'] for u in us])
    def prob(us):
        log=L(us)
        return np.column_stack([log-log.mean(1,keepdims=True),softmax(log,axis=1)])
    rooty=N(train);tx=X(train)
    wr,c0=fit(tx,rooty.mean(1),fam(train))
    wr2,_=fit(tx,rooty[:,:2].mean(1),fam(train))
    wb,_=fit(prob(train),rooty.mean(1),fam(train))
    np.save(base/'root_g8.npy',wr)
    y0=N(val).mean(1)
    models=dict(g2=score(X(val),wr2,(0,5)),g8=predict(X(val),'root'),behavior=score(prob(val),wb,(0,5)),constant=np.full(len(val),c0))
    assert np.allclose(models['g8'],score(X(val),wr,(0,5)))
    results=dict(excluded=excluded,rank=timings,root=metrics(y0,models,fam(val)),root_train=len(train),root_families=len(set(fam(train))))
    predictions=[dict(split='root',key=u,target=y0[k],**{name:v[k] for name,v in models.items()}) for k,u in enumerate(val)]
    x8=np.vstack([x2,np.stack([h for r,h in extra])])
    n8=np.array(n2+[r['counts'][r['i']]-1 for r,h in extra])
    f8=f2+[r['family'] for r,h in extra]
    assert not set(f8)&hold
    print('after_first:',len(x8),len(set(f8)),Counter(n8))
    w8,c8=fit(x8,n8,f8)
    np.save(base/'after_first_g8.npy',w8)
    results['training']=dict(fit_g2=len(n2),families_g2=len(set(f2)),fit_g8=len(n8),families_g8=len(set(f8)),added=len(extra),eligible=int((rooty>1).sum()),counts=np.bincount(n8).tolist())
    z2=score(H,w2,(1,4));z8=predict(H,'after_first')
    assert np.allclose(z8,score(H,w8,(1,4)))
    for split in ('natural','SG16','SFT','A','B'):
        ids=[];ys=[]
        for i,(x,t) in enumerate(zip(state,label)):
            if split=='natural':
                if x['split']!='natural' or t['N']==0:continue
                y=t['N']
            else:
                if x['split']!='panel' or x['readout']!=split:continue
                ns=[v[0] for v in t['draws'] if v[0]>0]
                if not ns:continue
                y=np.mean(ns)
            ids.append(i);ys.append(y)
            predictions.append(dict(split=split,key=x['key'],target=y,g2=z2[i],g8=z8[i]))
        print(split,end=' ')
        results[split]=metrics(np.array(ys),dict(g2=z2[ids],g8=z8[ids],constant=np.full(len(ids),c8)),[state[i]['family'] for i in ids])
    r=list(csv.DictReader((ref/'matched.csv').open()))
    i,j=[np.array([int(t[k]) for t in r]) for k in ['i','j']]
    assert all(state[m]['key']==x['key1'] and state[n]['key']==x['key2'] for m,n,x in zip(i,j,r))
    d=np.array([float(t['d']) for t in r])
    print('matched',end=' ')
    results['matched']=metrics(d,dict(g2=z2[i]-z2[j],g8=z8[i]-z8[j],zero=d*0),[state[k]['family'] for k in i])
    (base/'metrics.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    (base/'predictions.jsonl').write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in predictions))
if __name__=='__main__':main()
