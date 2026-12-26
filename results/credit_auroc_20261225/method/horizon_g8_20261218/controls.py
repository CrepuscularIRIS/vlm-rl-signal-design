import json,itertools,numpy as np
from train import base,fit,score,old,H,n2,f2,x2,state,label,w2,metrics
from horizon import predict
roots={};extra=[]
for k in range(4):
    with np.load(base/f'r{k}.npz') as a:
        for x,h in zip(json.loads(str(a['meta'])),a['h'],strict=True):
            if x['i']==-1:roots[x['uid']]=(x,h)
            elif x['family'] in set(f2):extra.append((x,h))
r=json.loads((base/'metrics.json').read_text())
w,_=fit(np.vstack([x2,np.stack([h for x,h in extra])]),n2+[x['counts'][x['i']]-1 for x,h in extra],f2+[x['family'] for x,h in extra])
report={'same_families':len(set(f2)),'same_n':len(n2)+len(extra)}
for key in ('natural','SG16'):
    ix=[];targets=[]
    for i,(x,v) in enumerate(zip(state,label)):
        if key=='natural':
            if x['split']!='natural' or not v['N']:continue
            targets.append(v['N'])
        else:
            if x['split']!='panel' or x['readout']!='SG16':continue
            ns=[n for n,_ in v['draws'] if n]
            if not ns: continue
            targets.append(np.mean(ns))
        ix.append(i)
    same=score(H[ix],w,(1,4));t=np.array(targets)
    fam=[state[i]['family'] for i in ix]
    models=dict(g2=score(H[ix],w2,(1,4)),same=same,g8=predict(H[ix],'after_first'))
    a=metrics(t,models,fam)
    a['same_minus_g2']=metrics(t,dict(g2=models['g2'],g8=same),fam)['diff']['g2']
    report[key]=a
    assert abs(a['mse']['g8']-r[key]['mse']['g8'])<1e-9
def split(test):
    v=[(x,h) for x,h in roots.values() if (x['step']==17)==test and x['uid'] not in r['excluded']]
    return np.stack([h for x,h in v]),np.array([x['counts'] for x,h in v]),[x['family'] for x,h in v]
X,N,f=split(False);Z,Y,g=split(True)
err=[]
for i,j in itertools.combinations(range(8),2):
    w,_=fit(X,N[:,[i,j]].mean(1),f)
    err.append((score(Z,w,(0,5))-Y.mean(1))**2)
e8=(predict(Z,'root')-Y.mean(1))**2
def meanfam(arr):return np.stack([np.asarray(arr)[np.array(g)==u].mean(0) for u in np.unique(g)])
m=meanfam(np.array(err).T);v=meanfam(e8)
assert np.allclose(m.mean(0)[0],r['root']['mse']['g2'])
d=v-m.mean(1);qs=np.random.default_rng(20261218).integers(len(v),size=(10000,len(v)))
report['root']=dict(min=m.mean(0).min(),max=m.mean(0).max(),mean=m.mean(),g8=v.mean(),lower_count=int(sum(m.mean(0)>v.mean())),diff=[d.mean(),*np.quantile(d[qs].mean(1),[.025,.975])])
print(report['root'])
(base/'controls.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
