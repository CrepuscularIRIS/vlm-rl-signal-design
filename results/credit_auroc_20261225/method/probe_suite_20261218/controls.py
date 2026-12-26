import pandas as pd,numpy as np,json,itertools
from suite import here,sample,ci
from depth import boot

def fixed(arm,split):
    path=here.parents[1]/'ideaspark_run/condition-continue-credit/gold_peak_conversion_20261217'
    a=pd.read_csv(path/(arm+'.csv.gz'))
    seen=set(a.sha[a.step<=split])
    a=a[(a.N==5)&(a.step>split)&~a.sha.isin(seen)].reset_index(drop=True)
    x=a[['G1','G2','G3','G4']].values
    y=a.Y.values
    i,j=np.asarray([(i,j) for ii in a.groupby('q').indices.values() for i in ii if y[i] for j in ii if not y[j]]).T
    fam=a.sha.values[i]
    assert np.all(fam==a.sha.values[j])
    win=pd.DataFrame((1+np.sign(x[i]-x[j]))/2).groupby(fam).mean().values
    src=a.src.values[i]
    by={s:dict(families=len(set(fam[src==s])),pairs=int((src==s).sum())) for s in sorted(set(src))}
    return dict(pairs=len(i),families=len(win),by_source=by,depth=[boot(t) for t in win.T],delta=boot(win[:,3]-win[:,0]))

def assess(data):
    f=np.array([v['forced'] for v in data])
    k=np.array([v['actual'] for v in data])
    pred=np.array([v['permission'] for v in data])
    assert f.shape==(len(set(v['family'] for v in data)),4) and k.shape==(len(data),8,2)
    # Per-family weight is number of admissible split choices for the all-6 average.
    def calc(splits):
        W=[];Z=[]
        for pair in splits:
            w=(f[:,pair].sum(1)==0).astype(float)
            z=f[:,sorted(set(range(4))-set(pair))].mean(1)
            W.append(w);Z.append(w*z)
        weights=np.sum(W,0); ix=weights>0; w=weights[ix]
        s=np.sum(Z,0)[ix]/w
        v=k[ix,:,1].mean(1)
        r=v-s
        M=sample(len(w))*w[None,:]
        def interval(x):return ci(np.average(x,weights=w),(M@x)/M.sum(1))
        p=pred[ix]
        mu=np.average(p,weights=w)
        return dict(families=len(w),pairs=int(w.sum()),V=interval(v),S=interval(s),gap=interval(r),
                    extra=interval(k[ix,:,0].mean(1)),delta_vs_flat=interval((p-r)**2-(mu-r)**2))
    return dict(first=calc([(0,1)]),pooled=calc(list(itertools.combinations(range(4),2))))
def main():
    rows=list(map(json.loads,(here/'scores.jsonl').open()))
    out={}
    for tag in ('SFT','A','B'):
        data=[r for r in rows if r['model']==tag]
        for name,s in [(tag,data),(tag+'_no_retry',[v for v in data if not v['retry']])]:
            out[name]=assess(s)
            for t,v in out[name].items():print(name,t,v['families'],np.round([v['V'][0],v['S'][0],*v['gap'],v['extra'][0],*v['delta_vs_flat']],4))
    for tag,split in [('H',38),('Gold16',12)]:
        v=out[tag]=fixed(tag,split)
        print(tag,v['families'],v['pairs'],v['by_source'],np.round([s[0] for s in v['depth']]+v['delta'],4))
    (here/'controls.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
