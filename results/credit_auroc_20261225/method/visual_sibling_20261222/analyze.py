from itertools import combinations
from collections import Counter
import numpy as np, json,csv
from pathlib import Path
base=Path(__file__).resolve().parent/'receipts'
keys=['main','deep','iou','area','color','positive']
def arrays(g):
    idx=np.flatnonzero(np.array(g['y'])>=0);y=np.array(g['y'])[idx]
    b=np.array(g['box'])[idx].astype(float)
    a=np.prod(b[:,2:]-b[:,:2],axis=-1)
    inter=np.maximum(0,np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2])).prod(-1)
    iou=inter/(a[:,None]+a[None,:]-inter)
    area=np.minimum(a[:,None],a[None,:])/np.maximum(a[:,None],a[None,:])
    def k(name):return np.array(g[name])[np.ix_(idx,idx)]
    return y,np.stack([k('main'),k('deep'),iou,area,k('color'),k('main')])
def scores(y,K):
    # Each candidate pair uses the same remaining 6 (or fewer) reference rows.
    i,j=np.where((y[:,None]==1)&(y[None,:]==0))
    w=np.broadcast_to(y.astype(float),(len(i),len(y))).copy()
    v=1-w
    w[np.arange(len(i)),i]=0;v[np.arange(len(j)),j]=0
    w/=w.sum(1,keepdims=True);v/=v.sum(1,keepdims=True)
    D=K[:,i,:]-K[:,j,:]
    diff=(D*(w-v)).sum(-1)
    diff[-1]=(D[-1]*w).sum(-1)
    return diff,i,j
def win(d):
    return .5+.5*((d>1e-12).astype(float)-(d< -1e-12).astype(float))
def shuffle(y,K):
    p=np.array(list(combinations(range(len(y)),2)))
    lab=np.zeros((len(list(combinations(range(len(y)),int(y.sum())))),len(y)),int)
    for r,ix in enumerate(combinations(range(len(y)),int(y.sum()))):lab[r,list(ix)]=1
    l,i,j=np.where((lab[:,:,None]==1)&(lab[:,None,:]==0))
    w=lab[l].astype(float);v=1-w
    w[np.arange(len(i)),i]=0;v[np.arange(len(j)),j]=0
    margin=((K[0,i]-K[0,j])*(w/(y.sum()-1)-v/(len(y)-y.sum()-1))).sum(1)
    return win(margin).reshape(len(lab),-1).mean(1)
def boot(a):
    rng=np.random.default_rng(20261222)
    b=np.concatenate([a[rng.integers(len(a),size=(200,len(a)))].mean(1) for _ in range(50)])
    return np.array([a.mean(0),*np.quantile(b,[.025,.975],axis=0)]).T.round(6).tolist()
if __name__=='__main__':
 data=list(map(json.loads,open(base/'kernels.jsonl')))
 sup=json.loads((base/'supply.json').read_text());details=[];out={};pairs=[]
 for panel in ['im','sg']:
    ds=[g for g in data if g['panel']==panel]
    for complete in (True,False):
        sel=[g for g in ds if not complete or min(g['y'])>=0]
        fam,fi,cnt=np.unique([g['fam'] for g in sel],return_counts=True,return_inverse=True)
        a=[];probs=[];red=[];cross=[];n=0;ties=0;positive=0;negative=0
        rng=np.random.default_rng(20261222)
        for g in sel:
            y,K=arrays(g);d,i,j=scores(y,K)
            q=win(d).mean(1);n+=len(i);ties+=int((abs(d[0])<=1e-12).sum())
            positive+=int(y.sum());negative+=int(len(y)-y.sum())
            a.append(np.r_[q,q[0]-q[2],q[0]-q[-1],q[1]-q[2],q[0]-q[1]])
            if complete:
                dist=shuffle(y,K);probs.append(rng.choice(dist,2000))
                for t,(ii,jj) in enumerate(zip(i,j)):
                    pairs.append([panel,g['step'],g['q'],g['fam'],int(ii),int(jj),*d[:,t].tolist()])
                details.append([panel,g['step'],g['q'],g['fam'],g['src'],len(i),*q.tolist()])
            neg=np.where(y==0)[0]
            ks=K[0,neg]
            s=ks[:,y==1].mean(1)-(ks[:,neg].sum(1)-ks[np.arange(len(neg)),neg])/(len(neg)-1)
            red.extend(np.maximum(s,0)/2)
            cross.extend(K[0][np.triu_indices(len(y),1)])
        a=np.stack(a)
        av=np.zeros((len(fam),a.shape[1]));np.add.at(av,fi,a);av/=cnt[:,None]
        result=dict(groups=len(sel),family=len(fam),pairs=n,pos=positive,neg=negative,ties=ties,sources=dict(Counter(g['src'] for g in sel)),
            stats=dict(zip(keys+['main-iou','main-positive','deep-iou','main-deep'],boot(av))),
            cos_q05_50_95=np.quantile(cross,[.05,.5,.95]).tolist(),
            reduction=dict(mean=float(np.mean(red)),fraction=float(np.mean(np.array(red)>0)),p95=float(np.quantile(red,.95))),
            tie_augmented_question_weighted=.5+float((a[:,0]-.5).sum())/sup[panel+'_one_each'])
        if complete:
            b=(np.stack(probs)/cnt[fi,None]).sum(0)/len(fam)
            result['shuffle']=np.r_[b.mean(),np.quantile(b,[.025,.975])].tolist()
            result['per_source']={s:[int(mask.sum()),float(a[mask,0].mean())] for s in result['sources'] for mask in [np.array([g['src']==s for g in sel])]}
        out[panel+('_full' if complete else '_all')]=result
 (base/'results.json').write_text(json.dumps(out,indent=2))
 for name,values,extra in [('pairs',pairs,['success_index','failure_index']),('groups',details,['source','n_pairs'])]:
    with (base/(name+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['panel','step','qid','family']+extra+keys);w.writerows(values)
 for k,v in out.items():print(k,v['groups'],v['stats']['main'],v['stats']['deep'],v['stats']['iou'])
