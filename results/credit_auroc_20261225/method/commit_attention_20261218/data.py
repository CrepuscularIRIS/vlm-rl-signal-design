from pathlib import Path
import numpy as np,json,itertools
from collections import Counter,defaultdict
base=Path(__file__).resolve().parent
def ci(v):
    v=np.asarray(v,float);n=len(v)
    if n==0:return None
    bs=np.random.default_rng(20261218).integers(n,size=(10000,n))
    return [v.mean(),*np.quantile(v[bs].mean(1),[.025,.975])]
def summarize(rows,key=None):
    by=defaultdict(list)
    for r in rows:by[r['family']].append(r[key] if key else 1.)
    return dict(n=len(rows),families=len(by),value=ci([np.mean(v) for v in by.values()]))
def load():
    cases=[];att={};time=[]
    for r in range(4):
        assert 'frozen True' in (base/f'out{r}.log').read_text()
        z=np.load(base/f'r{r}.npz')
        x=json.loads(str(z['meta']));cases.extend(x)
        A=z['att'];H=z['H']
        assert np.isfinite(A).all() and A.min()>=0 and A.sum(-1).max()<=1.00001
        assert A.ndim==5 and A.shape[-2:]==(2,2)
        time.append(dict(rows=len(x),shape=A.shape,seconds=float(z['seconds']),peakGB=float(z['peak'])/2**30))
        for m in x:
            if m['mc']:
                pp=np.array(m['probs'])
                assert abs(pp.sum()-1)<1e-5 and len(pp) in (4,5) and 0<=m['gold']<len(pp)
            if 'idx' not in m:continue
            key=(m['uid'],m['i'])
            assert key not in att and m['t']==1 and m['match']
            att[key]=m,A[m['idx']],H[m['idx']]
    return cases,att,time
def check():
    cases,att,times=load()
    bank=base.parent/'state_bank_20261218/bank'
    a,y=[list(map(json.loads,(bank/(k+'.jsonl')).open())) for k in ('state','labels')]
    f=np.load(bank/'hidden.npz')
    assert [x['key'] for x in a]==[x['key'] for x in y]==f['key'].tolist()
    ordered=json.load((base.parent/'logit_delta_20261218/ordered.json').open())
    old={};gold=[];archived_H=f['H']
    for i,(r,v) in enumerate(zip(a,y)):
        if r['split']=='panel' or (r['split']=='fit' and not v['N']):continue
        key=(r['uid'],r['sample']);m=att[key][0]
        assert m['family']==r['family'] and m['Y']==v['Y'] and m['T']==v['N']+1
        assert m['vis']==r['vis'] and r['length']==m['length'] and r['step']==m['step']
        old[key]=archived_H[i]
        if r['mc']:gold.append(abs(m['probs'][m['gold']]-r['gold']))
    for rank in range(4):
        z=np.load(base.parent/f'horizon_g8_20261218/r{rank}.npz')
        for r,h in zip(json.loads(str(z['meta'])),z['h'],strict=True):
            if r['i']<2:continue
            key=(r['uid'],r['i']);m=att[key][0]
            assert m['family']==r['family'] and [m['T'],m['Y']]==ordered[r['uid']][r['i']][:2]
            assert m['step']==r['step'] and r['vis']==m['vis'] and key not in old
            old[key]=h
    assert len(old)==1776 and set(old)==set(att)
    h1=np.stack(list(old.values())).astype(float)
    h2=np.stack([att[k][2] for k in old]).astype(float)
    cos=np.sum(h1*h2,1)/np.linalg.norm(h1,axis=1)/np.linalg.norm(h2,axis=1)
    diag=dict(runs=times,gold_n=len(gold),gold_error=max(gold),cos=np.quantile(cos,[0,.01,.5,1]).tolist(),
              exact=int((h1==h2).all(1).sum()),n=len(old))
    print(diag)
    (base/'checks.json').write_text(json.dumps(diag,indent=2)+'\n')
    assert max(gold)<.002 and min(cos)>.98
    keys=[k for k in old if att[k][0]['T']>1]
    return [att[k][0] for k in keys],np.stack([old[k] for k in keys]).astype(float),np.stack([att[k][1] for k in keys]).astype(float),np.stack([att[k][2] for k in keys]).astype(float)
if __name__=='__main__':check()
