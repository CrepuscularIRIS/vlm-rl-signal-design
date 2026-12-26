import json,numpy as np
from suite import here,ci,sample

def test(rows):
    n=len(rows)
    source=np.array([r['source'] for r in rows])
    natural=np.array([r['actual'] for r in rows])
    S=np.array([np.mean(r['forced']) for r in rows])
    V=natural[:,:,1].mean(1);L=natural[:,:,0].mean(1)
    B=np.vstack([np.ones(n),sample(n)])
    def interval(v):return ci(v[0],v[1:])
    result=dict(n=n,S=S.mean(),V=V.mean(),L=L.mean())
    for key,D in [('positive',np.array([r['permission']>0 for r in rows])),
                  ('lowG',np.array([r['gold']<.5 for r in rows]))]:
        q=B@(S+D*(V-S))/n
        rc=B@S/n;req=rc.copy()
        for bench in np.unique(source):
            b=B[:,source==bench];m=source==bench
            cost=b@L[m]
            prob=(b@(D[m]*L[m]))/np.where(cost>0,cost,1)
            frac=(b@D[m])/np.maximum(1,b.sum(1))
            prob=np.where(cost>0,prob,frac)
            assert np.all((prob>=0)&(prob<=1+1e-10)) and np.allclose(prob*cost,b@(D[m]*L[m]))
            rc+=prob*(b@(V[m]-S[m]))/n
            req+=frac*(b@(V[m]-S[m]))/n
        result[key]=dict(allowed=int(D.sum()),crops=(L*D).mean(),accuracy=q[0],
                         vs_natural=interval(q-B@V/n),vs_match_crops=interval(q-rc),vs_match_count=interval(q-req))
    return result
def run():
    rows=list(map(json.loads,(here/'scores.jsonl').open()))
    d={}
    for tag in ['SFT','A','B']:
        for filt in [False,True]:
            k=tag+('_clean' if filt else '')
            s=d[k]=test([r for r in rows if r['model']==tag and not (filt and r['retry'])])
            for t in ['positive','lowG']:
                v=s[t];print(k,t,v['allowed'],s['n'],np.round([s['V'],s['L'],v['crops'],v['accuracy'],*v['vs_match_crops'],*v['vs_match_count']],4))
    (here/'budget.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':run()
