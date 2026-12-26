import json
from analyze import Groups,save,here
import numpy as np,pandas as pd
from collections import Counter
from sklearn.metrics import roc_auc_score
rows=list(map(json.loads,(here.parent/'probe_suite_20261218/scores.jsonl').open()))
tests=pd.read_csv(here/'all.csv')
def compare(d):
    g=Groups(d)
    out=dict(**g.info)
    for t in ['full','source','uid']:
        if t=='uid' and d.uid.nunique()==len(d):continue
        out[t]=g.auc(d.long,d.R,control=None if t=='full' else d[t])
    W=np.vstack([np.ones(g.n),g.b])@g.A/g.n
    y=d.N.to_numpy()
    ss=W@((y-d.R.to_numpy())**2)
    assert np.allclose(W.sum(1),1) and np.isclose(ss[0],((d.R-d.N)**2).groupby(d.family).mean().mean())
    base=np.zeros(len(W))
    for src in d.src.unique():
        m=d.src.to_numpy()==src
        m1=W[:,m]@y[m]
        base+=W[:,m]@(y[m]**2)-m1**2/np.maximum(W[:,m].sum(1),1e-10)
    delta=ss-base
    out.update(mse=ss[0],source_mean_mse=base[0],delta=[delta[0],*np.quantile(delta[1:],[.025,.975])])
    out['by_src']={k:g.auc((d.long*(d.src==k)),d.R,control=d.src) for k in d.src.unique()}
    return out
results={}
for k in ['natural','SG16','SFT','A','B']:
    data=[]
    for r in rows:
        if r['model']!=k:continue
        n=np.array([n for n,y in r['actual'] if n>0])
        if not len(n):continue
        data.append(dict(uid=r['key'].split('/')[3],slot=int(r['key'].split('/')[-1]),family=r['family'],source=r['source'],src=r['source'],R=r['R'],N=n.mean(),long=(n>=3).mean()))
    d=pd.DataFrame(data)
    results[k]=compare(d)
    prev=json.loads((here.parent/"probe_suite_20261218/metrics.json").read_text())["results"][k]["horizon"]["metrics"]["R"]["loss"][0]
    assert np.isclose(prev,results[k]["mse"])
    if k=='natural':
        mc=d.merge(tests,on=['uid','slot','family'],suffixes=['','_other'])
        assert len(mc)==129 and np.allclose(mc.R,mc.R_other) and np.allclose(mc.N,mc.N_other)
        results['MC']=compare(mc)
        results['wrong']=compare(mc[mc.wrong])
for k,v in results.items():
    print(k,'n',v['families'],'mse/base/diff',np.round([v['mse'],v['source_mean_mse'],*v['delta']],4),'all',round(v['full']['auc'][0],3),'same',np.round(v['source']['auc'],3), 'uid',v.get('uid'))
save('budget.json',results)
stats=json.loads((here/'metrics.json').read_text())
for key in ['all','wrong']:
    d=pd.read_csv(here/(key+'.csv'))
    scores=stats[key]
    assert len(d)==scores['test']['rows']
    for target in ['N','long','Y','risk']:
        t=scores[target]
        for model,m in t['metrics'].items():
            x=(d[target]-d[target+'_'+model])**2
            assert np.isclose(x.groupby(d.family).mean().mean(),m['error'][0])
        assert np.isclose(t['diff']['GRD-GR'][0],t['metrics']['GRD']['error'][0]-t['metrics']['GR']['error'][0])
tr=pd.read_csv(here/'transitions.csv')
a=tr[tr.t==1]
assert len(a)==len(d)==82 and (a.D>0).all() and (a.M>0).all()
for target in ('changed','corrected','Y','ever','risk','locked'):
    xs=list(a.itertuples());counts=Counter(v.family for v in xs)
    cmp=[];wt=[]
    for p in xs:
        for q in xs:
            if getattr(p,target)!=1 or getattr(q,target)!=0:continue
            if p.src!=q.src or p.family==q.family or abs(p.G-q.G)>.10 or abs(p.R-q.R)>.50:continue
            cmp.append(.5+.5*np.sign(p.D-q.D)*(1 if target in ('locked','risk') else -1))
            wt.append(1/counts[p.family]/counts[q.family])
    result=next(iter(stats['transitions']['first']['auc'][target].values()))['matched']
    assert result['pairs']==len(cmp) and abs(np.average(cmp,weights=wt)-result['auc'][0])<1e-10
print('PASS: independent paired concordance, MSE and Brier, Horizon, matched support')
