from pathlib import Path
import json,csv,sys,collections
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'visual_sibling_20261222'))
from analyze import arrays,scores,win,boot,shuffle
base=Path('receipts')
def raw():
    prev={x['index']:x for x in map(json.loads,open('../visual_sibling_20261222/receipts/kernels.jsonl')) if x['panel']=='sg' and min(x['y'])>=0}
    out=sorted([r for file in sorted(base.glob('out?.jsonl')) for r in map(json.loads,file.open())],key=lambda x:x['index'])
    assert len(out)==len(prev)==len(set(a['index'] for a in out))==787
    for x in out:
        g=prev[x['index']]
        assert x['q']==g['q'] and x['step']==g['step']
        yield x,g
def prepare(x,g):
    y,original=arrays(g)
    k={key:np.array(val) for key,val in x['kernels'].items()}
    L=np.array(x['length'])
    k.update(vision=original[0],iou=original[2],length=np.minimum.outer(L,L)/np.maximum.outer(L,L))
    for v in k.values():
        assert np.isfinite(v).all() and np.allclose(v,v.T,atol=1e-5) and np.allclose(np.diag(v),1.,atol=1e-4)
    d,i,j=scores(y,np.stack(list(k.values())+[original[0]]))
    lp=np.array(x['avg_lp'])
    margins={**dict(zip(k,d[:-1])), 'avg_lp':lp[i]-lp[j]}
    return y,k,i,j,margins
diff=[('observe','request'),('observe','vision'),('observe','iou'),('image','vision'),('request','words'),('res_request','words'),('res_request','request'),('head','res_request'),('res_box','iou'),('head','words'),('request','iou')]
def report(panel,items):
    per=[];pair=[];stats=[];meta=[];lookup=[]
    for x,g in items:
        y,k,i,j,m=prepare(x,g)
        s={key:win(margin).mean() for key,margin in m.items()}
        s.update({a+'-'+b:s[a]-s[b] for a,b in diff})
        stats.append(list(s.values()));meta.append(g)
        lead=[panel,x['step'],x['q'],g['fam'],g['src']]
        per.append(lead+[len(i),*s.values()])
        pair.extend([lead+[int(a),int(b),*[v[t] for v in m.values()]] for t,(a,b) in enumerate(zip(i,j))])
        lookup.append((y,k))
    fam,fi,cnt=np.unique([g['fam'] for g in meta],return_counts=True,return_inverse=True)
    raw=np.array(stats);avg=np.zeros((len(fam),raw.shape[1]))
    np.add.at(avg,fi,raw);avg/=cnt[:,None]
    out=dict(questions=len(items),families=len(fam),pairs=len(pair),source=dict(collections.Counter(g['src'] for g in meta)),scores=dict(zip(s,boot(avg))))
    rng=np.random.default_rng(20261222);out['null']={}
    for key in ['request','observe','res_request','head']:
        sample=np.zeros(2000)
        for n,(y,k) in enumerate(lookup):
            sh=shuffle(y,k[key][None])
            sample+=rng.choice(sh,2000)/cnt[fi[n]]
        sample/=len(fam)
        out['null'][key]=[float(sample.mean()),*np.quantile(sample,[.025,.975]).tolist()]
    out['by_source']={}
    for src in out['source']:
        mask=np.array([g['src']==src for g in meta])
        out['by_source'][src]=dict(zip(s,raw[mask].mean(0).round(6).tolist()))
    for label,rows,fields in [('group',per,['n_pairs',*s]),('pair',pair,['i','j',*m])]:
        with (base/f'{panel}_{label}.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['panel','step','qid','family','source',*fields]);w.writerows(rows)
    return out
if __name__=='__main__':
    data=list(raw())
    o={}
    for panel,f in [('sg9',lambda s:s==9),('sg10_16',lambda s:s>9)]:
        o[panel]=report(panel,[(x,g) for x,g in data if f(g['step'])])
    checks=np.array([r for x,g in data for r in x['checks']])
    times=np.array([x['sec'] for x,g in data])
    o['audit']=dict(median_ms=(np.median(times,axis=0)*1000).tolist(),p95_ms=(np.quantile(times,.95,axis=0)*1000).tolist(),
     root_max=max(x['root_error'] for x,g in data),root_nonzero=sum(x['root_error']>0 for x,g in data),check_rows=len(checks),
     check_tokens=int(checks[:,1].sum()),mae=float(np.average(checks[:,2],weights=checks[:,1])),max_error=float(checks[:,3].max()))
    (base/'stats.json').write_text(json.dumps(o,indent=2))
    print(o['audit'])
