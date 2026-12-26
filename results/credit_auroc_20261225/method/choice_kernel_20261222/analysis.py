"""Pre-specified family-weighted first-request diagnostics."""
import csv, json, sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'visual_sibling_20261222'))
from analyze import scores,win,boot,shuffle,arrays
base=root/'receipts'
fields=['caption','bbox','joint']
names='HXUTPG'
def cosine(a):
    n=np.diagonal(a,axis1=-1,axis2=-2)
    assert np.isfinite(a).all() and (n>0).all()
    return a/np.sqrt(n[...,None,:]*n[..., :,None])
def weights(y):
    m,n=y.sum(),len(y)-y.sum()
    assert m>=2 and n>=2 and np.isin(y,[0,1]).all()
    a,b=y,1-y
    u=np.outer(a,a)/(m*(m-1))+np.outer(b,b)/(n*(n-1))-(np.outer(a,b)+np.outer(b,a))/(m*n)
    np.fill_diagonal(u,0)
    return u
def measures(r,g,old,audit):
    assert r['q']==g['q']==old['q'] and r['step']==g['step']==old['step']
    assert old['length']==r['length'][2]
    y,ref=arrays(g)
    raw=np.array(r['raw'])
    assert raw.shape==(3,7,8,8)
    kernel=cosine(raw[:,:6])
    K={f+'_'+z:kernel[i,j] for i,f in enumerate(fields) for j,z in enumerate(names)}
    K.update(end=np.array(r['request']),iou=ref[2],vision=ref[0])
    for name,other in zip(['joint_X','joint_U','joint_G','caption_U','bbox_U','end'],
                          ['words','res_request','head','res_caption','res_box','request']):
        error=abs(K[name]-np.array(old['kernels'][other]))
        audit[name].extend(error[np.triu_indices(8,1)])
    audit['mean_logp'].extend(abs(np.array(r['avg_lp'])-old['avg_lp']))
    d,i,j=scores(y,np.stack([*K.values(),ref[0]]))
    margins=dict(zip(K,d[:-1]))
    s={key:win(v).mean() for key,v in margins.items()}
    for f in fields:
        for a,b in ['TG','HG','XU','HT','TP','PG','TX','GU']:
            s[f+'_'+a+'-'+b]=s[f+'_'+a]-s[f+'_'+b]
        s[f+'_end-H']=s['end']-s[f+'_H']
    for a,b in [('caption','bbox'),('joint','bbox'),('joint','caption')]:
        for z in names:
            s[a+'-'+b+'_'+z]=s[a+'_'+z]-s[b+'_'+z]
    # Strictly raw (pre-cosine) off-diagonal margin with shared leave-pair-out reference.
    A=(raw*weights(y)).sum((-1,-2))
    err=raw[:,5]-raw[:,3]-raw[:,4]+raw[:,6]+raw[:,6].transpose(0,2,1)
    audit['relative_gram_error'].extend(np.max(abs(err),axis=(1,2))/np.max(abs(raw[:,3]),axis=(1,2)))
    for t,f in enumerate(fields):
        for z,col in [('T',3),('P',4),('TP',6),('G',5)]:
            s[f+'_raw_'+z]=A[t,col]
        s[f+'_raw_T-G']=A[t,3]-A[t,5]
        t2,p2,g2,tp=np.diagonal(raw[t,3:],axis1=-2,axis2=-1)
        s[f+'_cosTP']=np.mean(tp/np.sqrt(t2*p2))
        s[f+'_ratioGT']=np.sqrt(g2/t2).mean()
    return y,K,s,margins,i,j

def family_mean(mat,fi,cnt):
    out=np.zeros((len(cnt),mat.shape[1]))
    np.add.at(out,fi,mat)
    return out/cnt[:,None]

def report(tag,items,audit):
    fam,fi,cnt=np.unique([g['fam'] for _,g,_ in items],return_inverse=True,return_counts=True)
    stat=[]
    rng=np.random.default_rng(20261222)
    null=np.zeros((3,2000))
    pairs=0
    with (base/f'{tag}_group.csv').open('w') as gf, (base/f'{tag}_pair.csv').open('w') as pf:
        gw,pw=csv.writer(gf),csv.writer(pf)
        for q,(r,g,old) in enumerate(items):
            y,K,s,m,i,j=measures(r,g,old,audit)
            ds=np.stack([shuffle(y,K[key][None]) for key in ['joint_T','joint_G']])
            sample=ds[:,rng.integers(ds.shape[1],size=2000)]
            null+=np.vstack([sample,sample[0]-sample[1]])/cnt[fi[q]]/len(fam)
            lead=[g[k] for k in ['index','step','q','fam','src']]
            if not q:
                head=['index','step','qid','family','source']
                gw.writerow([*head,'pairs',*s])
                pw.writerow([*head,'success','failure',*m])
            gw.writerow([*lead,len(i),*s.values()])
            pw.writerows([*lead,a,b,*v] for a,b,v in zip(i,j,zip(*m.values())))
            pairs+=len(i)
            stat.append(list(s.values()))
    mat=np.array(stat)
    agg=family_mean(mat,fi,cnt)
    # Limit temporary memory used by resampling.
    ci=sum((boot(agg[:,a:a+12]) for a in range(0,agg.shape[1],12)),[])
    result=dict(groups=len(items),families=len(cnt),pairs=pairs,scores=dict(zip(s,ci)),
        null=dict(zip(['joint_T','joint_G','joint_T-G'],np.c_[null.mean(1),np.quantile(null,[.025,.975],axis=1).T].tolist())))
    for axis in ['step','src']:
        vals=np.array([g[axis] for _,g,_ in items])
        result[axis]={str(a):dict(groups=int(sum(vals==a)),qmean=dict(zip(s,mat[vals==a].mean(0).tolist()))) for a in np.unique(vals)}
    return result

def main():
    vis={r['index']:r for r in map(json.loads,(root.parent/'visual_sibling_20261222/receipts/kernels.jsonl').open()) if r['panel']=='sg' and min(r['y'])>=0}
    prev={r['index']:r for f in (root.parent/'hidden_sibling_20261222/receipts').glob('out?.jsonl') for r in map(json.loads,f.open())}
    rows=sorted([r for f in base.glob('data?.jsonl') for r in map(json.loads,f.open())],key=lambda r:r['index'])
    assert set(prev)==set(vis)==set(r['index'] for r in rows) and len(rows)==len(vis)==787
    items=[(r,vis[r['index']],prev[r['index']]) for r in rows]
    out={};audit=defaultdict(list)
    for tag,l,h in [('sg9',9,9),('sg10_16',10,16)]:
        out[tag]=report(tag,[t for t in items if l<=t[0]['step']<=h],audit)
        print(tag,{k:v for k,v in out[tag]['scores'].items() if k.startswith('joint_')})
    assert max(audit['joint_X'])<1e-10 and max(audit['relative_gram_error'])<1e-4
    out['audit']={k:dict(mean=np.mean(v),p95=np.quantile(v,.95),max=np.max(v)) for k,v in audit.items()}
    out['direct']=[r['check'] for r in rows if r['check']]
    times=np.array([r['sec'] for r in rows])
    out['median_ms']=(np.median(times,0)*1000).tolist()
    out['total_tokens']=np.array([r['length'] for r in rows]).sum((0,2)).tolist()
    (base/'stats.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
