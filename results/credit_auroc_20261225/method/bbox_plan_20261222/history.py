import gzip,json,hashlib
from collections import Counter
from analysis_ab import *
def iou(b):
    b=np.array(b,float)
    area=np.prod(b[:,2:]-b[:,:2],1)
    inter=np.maximum(0,np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2])).prod(-1)
    return inter/(area[:,None]+area[None,:]-inter)
def main():
    lookup={(s,u,i):(b,h) for s,u,i,b,h in map(json.loads,gzip.open(base/'boxes.gz'))}
    assert len(lookup)==16384
    gs=sorted([g for f in (data/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open())],key=lambda r:r['index'])
    out={}
    with (base/'four_cells.csv').open('w') as log:
        wr=csv.writer(log);wr.writerow(['index','q','fam','step','n','LL','LR','RL','RR','left_gap','right_gap','opposite'])
        for tag,sub in [('sg9',[g for g in gs if g['step']==9]),('sg10_16',[g for g in gs if g['step']>9])]:
            counts=Counter();features=[];meta=[]
            for g in sub:
                rows=[]
                for j,r in enumerate(g['rows']):
                    b,h=lookup[g['step'],g['q'],j]
                    assert h==hashlib.sha256(json.dumps(r['req']).encode()).hexdigest()
                    assert b[1]==g['box'][j] and b[0]==[0,0,*g['size']]
                    if len(b)>=3:rows.append((b[1],b[2],g['y'][j]))
                counts['groups']+=1;counts['second_requests']+=len(rows)
                counts['any_second']+=bool(rows)
                w=g['size'][0]
                cells=[[] for _ in range(4)]
                for a,b,y in rows:cells[2*int(a[0]+a[2]>=w)+int(b[0]+b[2]>=w)].append(y)
                low=min(map(len,cells));gap=[None,None];flip=None
                if low:
                    gap=[float(np.mean(cells[i+1])-np.mean(cells[i])) for i in (0,2)]
                    flip=gap[0]*gap[1]<0
                    counts['all_four']+=1;counts['opposite']+=int(flip)
                    counts['replicated']+=int(low>=2);counts['replicated_opposite']+=int(low>=2 and flip)
                wr.writerow([g['index'],g['q'],g['fam'],g['step'],len(rows),*map(len,cells),*gap,flip])
                ys=np.array([r[2] for r in rows])
                if min(ys.sum(),len(ys)-ys.sum())<2:continue
                H=iou([r[0] for r in rows]);A=iou([r[1] for r in rows])
                d,i,j=scores(ys,np.stack([H,A,H*A,H]))
                features.append(d[:3].T);meta.append(g)
            if features:
                fam,fi,cnt=np.unique([r['fam'] for r in meta],return_inverse=True,return_counts=True)
                idx=np.repeat(np.arange(len(meta)),list(map(len,features)))
                folds=np.array([fold(r['fam']) for r in meta])[idx]
                x=np.concatenate(features)
                w=1/(cnt[fi[idx]]*np.bincount(idx)[idx])
                v={}
                for label,cols in [('hist',[0]),('act',[1]),('sum',[0,1]),('inter',[0,1,2])]:
                    z=crossfit(x[:,cols],folds,w)
                    for met,val in [('auc',win(z)),('loss',np.logaddexp(0,-z))]:
                        v[label+met]=np.bincount(idx,weights=val)/np.bincount(idx)
                for a,b in [('sum','hist'),('sum','act'),('inter','sum')]:
                    v[a+'-'+b]=v[a+'auc']-v[b+'auc']
                    v[a+'-'+b+'_loss']=v[b+'loss']-v[a+'loss']
                stats=dict(zip(v,boot(family_mean(np.stack(list(v.values()),1),fi,cnt))))
                out[tag]=dict(supply=dict(counts),families=len(fam),groups=len(meta),pairs=len(x),stats=stats,
                    src=dict(Counter(r['src'] for r in meta)))
    (base/'history.json').write_text(json.dumps(out,indent=2))
    print(out)
if __name__=='__main__':main()
