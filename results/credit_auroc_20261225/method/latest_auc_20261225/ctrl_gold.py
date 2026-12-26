"""Read-only CPU diagnostic. Run from any directory with Python, numpy and pandas."""
from pathlib import Path
from itertools import combinations
import json
import pandas as pd
import numpy as np

OUT=Path(__file__).resolve().parent
P=OUT.parents[1]/'ideaspark_run/condition-continue-credit'
Q=P/'three_questions_20261213'
D=P/'commit_retest_20261215'
K=P/'b_rc_training_20261206/receipts/headerfix1/step16/eval/baselines/B.jsonl'
DEAD=.05
rng=np.random.default_rng(20261216)
N=4000
def interval(a):
    return np.round([a[0],*np.nanquantile(a[1:],[.025,.975])],5).tolist()

def weights(fam):
    idx,f=pd.factorize(fam)
    assert min(idx)>=0
    return np.vstack([np.ones(len(f)),rng.multinomial(len(f),np.full(len(f),1/len(f)),size=N)])[:,idx]

def family(df,cols):
    m=df.groupby('sha')[cols].mean()
    if not len(m):return {}
    return {c:interval(v) for c,v in zip(cols,(weights(m.index)@m.values/len(m)).T)}

def auc_boot(d,s,y):
    w=weights(d.sha)
    p=np.where(y==1)[0]
    n=np.where(y==0)[0]
    def auc(x):
        a=x[p]
        idx=n[np.argsort(x[n])]
        b=x[idx]
        cw=np.pad(np.cumsum(w[:,idx],1),((0,0),(1,0)))
        mid=.5*(cw[:,np.searchsorted(b,a,'left')]+cw[:,np.searchsorted(b,a,'right')])
        den=w[:,p].sum(1)*cw[:,-1]
        return np.divide((mid*w[:,p]).sum(1),den,out=np.full(len(w),np.nan),where=den>0)
    r=[auc(np.asarray(z)) for z in s]
    return [interval(z) for z in [*r,r[0]-r[1],r[0]-r[2]]]

def label(box,refs):
    a,b,c,d=box
    if all(a<=l and b<=t and c>=r and d>=u for l,t,r,u in refs):return 'hit'
    if all(a>=r or c<=l or b>=u or d<=t for l,t,r,u in refs):return 'miss'
    return 'partial'

def controlled():
    out=[]
    for q in json.loads((Q/'panel.json').read_text()):
        if not q['miss']:continue
        r=json.loads((Q/'receipt/rows'/(q['uid']+'.json')).read_text())
        assert r['uid']==q['uid'] and r['sizes']['target']==r['sizes']['miss']
        row=dict(uid=q['uid'],sha=r['sha'],bench=q['bench'],Y=int(r['answers']['target']['Y']))
        for k in ['target','miss']:
            assert r['boxes'][k]==q[k] and label(q[k],q['refs'])==('hit' if k=='target' else 'miss')
            opts=r['probes'][k]['option']
            assert np.isclose(np.exp(list(opts.values())).sum(),1,atol=1e-5)
            row[k]=np.exp(opts[q['gt']])
        out.append(row)
    z=pd.DataFrame(out)
    assert len(z)==555 and z.sha.nunique()==531
    z['delta']=z.target-z.miss
    z['rank']=.5+.5*np.sign(z.delta)
    z['tie_rank']=.5+.5*np.where(z.delta.abs()>DEAD,np.sign(z.delta),0)
    z.to_csv(OUT/'controlled.csv',index=False)
    for k,a in [('all',z),*z.groupby('bench')]:
        print('controlled',k,len(a),a.sha.nunique(),a.tie_rank.value_counts().to_dict(),family(a,['rank','tie_rank','delta','Y']))
        print('Y auc target,miss,delta,target-minus-missAUC,target-minus-deltaAUC',auc_boot(a,[a.target,a.miss,a.delta],a.Y))
controlled()
