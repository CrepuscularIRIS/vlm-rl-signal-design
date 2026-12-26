"""B51 frozen diagnostics only. Recompute statistics from paired receipts, no tuning."""
from pathlib import Path
import json, numpy as np, hashlib
from collections import Counter
D=Path('../../ideaspark_run/condition-continue-credit/three_questions_20261213').resolve()
R=D/'receipt'
N=20000
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(o):
    def prob(key):
        x=np.array(list(o[key].values()),float)
        assert np.isfinite(x).all() and len(x)>1
        p=np.exp(x-x.max());return p/p.sum()
    p=prob('option');r=prob('route')
    return [r[list(o['route']).index(' commit')],max(p),sum(p*np.log(p))]
def auc(x,y,w):
    # Each row of w contains the per-question multiplicity of a paired resample.
    o=np.argsort(y);v=y[o];lo=np.searchsorted(v,x);hi=np.searchsorted(v,x,'right')
    cnt=np.pad(np.cumsum(w[:,o],axis=1),((0,0),(1,0)))
    return ((cnt[:,lo]+cnt[:,hi])*w).sum(1)/(2*w.sum(1)**2)
def stats(xs,which):
    n=len(xs);f,idx=np.unique([x['sha'] for x in xs],return_inverse=True);m=len(f)
    rng=np.random.default_rng(20261213)
    def boot():
        yield np.ones((1,n),int)
        for i in range(0,N,400):yield rng.multinomial(m,np.full(m,1/m),size=min(400,N-i))[:,idx]
    out=dict(n=n,families=m)
    def ci(a):return [a[0],*np.quantile(a[1:],[.025,.975])]
    if which!='probes':
        a,b=np.array([(x['target'],x[which]) for x in xs]).T
        v=np.concatenate([(w*(a-b)).sum(1)/w.sum(1) for w in boot()])
        out.update(target=sum(a),control=sum(b),gain=sum(a>b),loss=sum(a<b),delta=ci(v))
    else:
        vals=np.array([x['probes'] for x in xs])
        for j,label in enumerate(['commit','max_p','neg_entropy']):
            a,b=vals[:,:,j].T
            sign=np.sign(a-b)
            v=np.concatenate([np.column_stack((auc(a,b,w),.5+.5*(w*sign).sum(1)/w.sum(1))) for w in boot()])
            out[label]=dict(auc=ci(v[:,0]),paired=ci(v[:,1]),wins=sum(a>b),ties=sum(a==b),target=a.mean(),miss=b.mean())
    return out
def run():
    assert (R/'done').exists() and all((R/f'{s}.exit').read_text().strip()=='0' for s in ['sequence','rank0','rank1','rank2','rank3'])
    for line in (R/'inputs.sha256').read_text().splitlines():
        h,p=line.split()
        if '/' not in p: assert h==sha(D/p)
    panel=load(D/'panel.json');rows=[];diag=Counter()
    assert len(panel)==len(list((R/'rows').glob('*.json')))==941
    for q in panel:
        u=q['uid'];r=load(R/'rows'/f'{u}.json')
        assert r['uid']==u and all(r['boxes'].get(k)==q[k] for k in ['target','nat','miss'])
        x=dict(sha=r['sha'],bench=q['bench'],uid=u,natural=int(q['Y']))
        for k,t in r['answers'].items():
            assert t['uid']==u and t['benchmark']==q['bench'] and t['new_crops']==0
            diag[k+'_invalid']+=int(not t['legal']);diag[k+'_retry']+=int(bool(t['prefill_retry']))
            x[k]=int(t['Y']);assert x[k] in [0,1]
        if q['nat']:
            assert len({v['original_attempt']['seed'] for v in r['answers'].values()})==1
        if q['miss']:
            assert r['sizes']['target']==r['sizes']['miss']
            x['probes']=[metrics(r['probes'][k]) for k in ['target','miss']]
        rows.append(x)
    out=dict(check=diag)
    for w,n in [('natural',941),('nat',940),('probes',555)]:
        xs=[x for x in rows if w in x];assert len(xs)==n,(w,len(xs))
        out[w]={b:stats([x for x in xs if b in ['all',x['bench']]],w) for b in ['all',*sorted({x['bench'] for x in xs})]}
    Path('controlled.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item(),allow_nan=False))
    print(diag)
    for k in ['natural','nat','probes']:print(k,out[k]['all'])
if __name__=='__main__':run()
