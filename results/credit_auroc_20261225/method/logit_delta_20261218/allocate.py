from pair import *
def allocation(path):
    rows=list(csv.DictReader(path.open()))
    a=np.array([[int(c) for c in r['repC']] for r in rows])
    e=np.array([float(r['e']) for r in rows])
    assert a.shape==(152,8)
    B=38
    def setup(split):
        k=a[:,split].sum(1)
        available=(k==0)|(k==4)
        hit=(a.sum(1)>0)&(a.sum(1)<8)
        gain=available&hit
        score=np.where(k==0,1-(1-e)**4,1-e**4)
        return k,available,hit,gain,score
    def calc(split):
        k,available,hit,gain,score=setup(split)
        j=np.flatnonzero(available)
        assert len(j)>=B
        best=j[np.argsort(-score[j],kind='stable')[:B]]
        center=j[np.argsort(abs(e[j]-.5),kind='stable')[:B]]
        return dict(start=int((~available).sum()),eligible=len(j),full=int(hit.sum()),possible=int(gain.sum()),pred=score[best].sum(),
                    logits=int(gain[best].sum()),entropy=int(gain[center].sum()),random=gain[j].mean()*B,
                    all_opp=int(sum((a[best].sum(1)>=2)&(a[best].sum(1)<=6))))
    splits=list(itertools.combinations(range(8),4))
    fixed=calc(splits[0])
    stats=[calc(split) for split in splits]
    k,eligible,hit,gain,s=setup(splits[0])
    boot=np.random.default_rng(20261218).integers(152,size=(10000,152))
    top=np.take_along_axis(boot,np.argsort(-np.where(eligible,s,-1.)[boot],axis=1,kind='stable')[:,:B],axis=1)
    assert np.all(eligible[top])
    delta=gain[top].sum(1)-B*gain[boot].sum(1)/eligible[boot].sum(1)
    return dict(fixed=fixed,added_vs_random=[fixed['logits']-fixed['random'],*np.quantile(delta,[.025,.975])],
       all70={key:np.mean([d[key] for d in stats]) for key in fixed})
out={tag:allocation(base/f'gate_{tag}.csv') for tag in ['SFT','A','B']}
dump('allocation.json',out)
for k,x in out.items(): print(k,x)
