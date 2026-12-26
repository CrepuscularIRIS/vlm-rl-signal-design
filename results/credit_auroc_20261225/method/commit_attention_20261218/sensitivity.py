"""Post-hoc: compare conditional AUROCs within source and trajectory length, remove ties."""
from data import *
def conditional(z,group,key):
    f,inv,cnt=np.unique([v['family'] for v in z],return_inverse=True,return_counts=True)
    n=len(f)
    A=(inv[None,:]==np.arange(n)[:,None])/cnt[:,None]
    bs=np.random.default_rng(20261218).integers(n,size=(10000,n))
    bw=np.zeros((10000,n));np.add.at(bw,(np.arange(10000)[:,None],bs),1)
    target=np.array([v[key] for v in z])
    grp=np.array([group(v) for v in z])
    mask=target[:,None]*(1-target)[None,:]*(grp[:,None]==grp[None,:])
    den=A@mask@A.T
    db=((bw@den)*bw).sum(1)
    series={}
    for name in ('G1','confidence1','margin1'):
        sc=np.array([v[name] for v in z])
        win=(1+np.sign(sc[:,None]-sc[None,:]))*.5
        num=A@(win*mask)@A.T
        with np.errstate(invalid='ignore',divide='ignore'):
            series[name]=np.r_[num.sum()/den.sum(),((bw@num)*bw).sum(1)/db]
    series['max_minus_G']=series['confidence1']-series['G1']
    out=dict(n=len(z),families=n,pairs=int(mask.sum()),informative=int(np.sum((den.sum(1)+den.sum(0))>0)))
    for k,v in series.items():
        out[k]=[v[0],*np.quantile(v[1:][np.isfinite(v[1:])],[.025,.975])]
    return out
def run():
    rows=list(map(json.loads,(base/'paths.jsonl').open()))
    z=[v for v in rows if v['T']>=2]
    out={}
    for name,g in [('all',lambda v:0),('source_cost',lambda v:(v['uid'].split(':')[1]+str(v['T']))),
                   ('no_ties',lambda v:0),('within_uid',lambda v:v['uid'])]:
        a=[v for v in z if name!='no_ties' or min(v['margin'][1:])>0]
        for target in ['stable1','Y']:
            r=out[name+'_'+target]=conditional(a,g,target)
            print(name,target,r['n'],r['informative'],r['pairs'],np.round([*r['confidence1'],r['G1'][0],*r['max_minus_G']],4))
    for subset,cond in [('all',lambda v:True),('no_tie',lambda v:min(v['margin'])>0)]:
        a=[v for v in rows if cond(v) and v['early']]
        out[subset+'_early']=dict(revert=summarize(a,'revert'),y=summarize(a,'Y'))
        print(subset,len(a),sum(v['revert'] for v in a),sum(v['Y'] for v in a))
    e=[v for v in z if v['confidence1']>=.9]
    print('high confidence',len(e),sum(v['stable1'] for v in e),sum(v['stable1'] and v['wrong1'] for v in e))
    (base/'sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
