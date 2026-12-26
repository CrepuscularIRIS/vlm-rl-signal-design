from train import load,base
from future import predict,gold_readout
import csv,json
import numpy as np
from sklearn.metrics import roc_auc_score,brier_score_loss
from collections import Counter
a,y,h,g,Y,N,lp,H,j=load()
test=[i for i,r in enumerate(a) if r['split']!='fit']
states=[a[i] for i in test]
p=predict(h[test])
assert np.allclose(p['by_k'][:,-1],p['F'])
assert np.allclose(p['success_at'].sum(1)+p['failure_at'].sum(1),1)
assert (np.diff(p['by_k'])>=0).all()
assert np.allclose(predict(h[test[0]])['F'],p['F'][0])
for bad in [[],np.zeros(2561),np.full(2560,np.nan)]:
    try:predict(bad)
    except ValueError:pass
    else:raise AssertionError
gold=gold_readout(*[[r[k] for r in states] for k in ['gold','mc','lp','temperature']],p['horizon'])
pC=np.array([r['p_continue'] for r in a])
for name,select in [('fit0',[i for i,v in enumerate(y) if a[i]['split']=='fit' and v['N']==0]),
                    ('fit+',j[j>=0]),('K8+',[i for i in test if a[i]['split']=='panel' and any(n>0 for n,w in y[i]['draws'])])]:
    print('pC',name,len(select),np.round(np.quantile(pC[select],[0,.5,1]),5))
rows={r['key']:r for r in csv.DictReader((base/'rows.csv').open())}
for i,r in enumerate(states):
    if r['key'] in rows:
        assert np.isclose(gold['F'][i],float(rows[r['key']]['base']))
        assert np.isclose(p['F'][i],float(rows[r['key']]['F']))
met=json.loads((base/'metrics.json').read_text())['tests']
ext=json.loads((base/'extra.json').read_text())
for tag in met:
    keep=[(i,k) for i,k in enumerate(test) if a[k]['key'] in rows and
          (a[k]['split']=='natural' if tag=='natural' else a[k]['split']=='panel' and a[k]['readout']==tag)]
    counts=Counter(a[k]['family'] for i,k in keep)
    pts=[]
    for i,k in keep:
        ds=[(n,b) for n,b in (y[k]['draws'] or [[y[k]['N'],y[k]['Y']]]) if n>0]
        for n,b in ds:pts.append((b,1/(counts[a[k]['family']]*len(ds)),p['F'][i],gold['F'][i],gold['long_failure'][i],int(n>=3 and not b)))
    b,w,f,q,u,v=np.array(pts).T
    m=met[tag]['all']
    targets=[(b,f,m['metrics']['F']),(b,q,m['metrics']['base'])]
    if tag in ('natural','SG16'):targets.append((v,u,ext['long_failure'][tag]['metrics']['GLR']))
    for t,score,stats in targets:
        assert np.isclose(roc_auc_score(t,score,sample_weight=w),stats['auc'][0])
        assert np.isclose(brier_score_loss(t,score,sample_weight=w),stats['brier'][0])
    print(tag,'validated on draws',len(b),'families',len(counts))
print('PASS')
