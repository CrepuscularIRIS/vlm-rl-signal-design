"""Post-hoc, frozen forecasts. Families selected with SFT only."""
import json
import numpy as np
from pathlib import Path
from suite import Panel
p=Path(__file__).resolve().parent
def rows(path):return list(map(json.loads,(p.parent/path).open()))
states={x['key']:x for x in rows('state_bank_20261218/bank/state.jsonl')}
D={m:{} for m in ['SFT','B','SG16']}
for f,m in [('scores.jsonl','B'),('../probe_suite_20261218/scores.jsonl','SFT')]:
 for r in map(json.loads,open(f)):
    if r['model']==m:D[m][r['family']]=r
del D['SG16']
def selected(r):
    return not sum(r['forced']) and {y for n,y in r['actual'] if n>0}=={0,1}
sub=sorted(f for f,r in D['SFT'].items() if selected(r))
assert len(sub)==27
for f in sub:
    x=[states[d[f]['key']] for d in D.values()]
    assert len({(r['prefix'],r['uid'],r['temperature'],r['budget']) for r in x})==1
out={}
for model in ['B']:
    r=[D[model][f] for f in sub]
    a=[states[x['key']] for x in r]
    panel=Panel(a,np.arange(len(a)))
    e=np.array([x['p_continue'] for x in a])
    h=np.array([x['R'] for x in r])
    n,y=np.asarray([x['actual'] for x in r]).transpose(2,0,1)
    assert n.shape==(27,8)
    assert n.min()>=0 and n.max()<=4
    z=out[model]={}
    cost=n.mean(1)
    z['cost']=panel.run(cost,dict(eR=e*h,constant=cost.mean(),scaled_e=e*(e@cost)/(e@e)),[('eR','constant'),('eR','scaled_e')],True)
    print(model,'cost',cost.mean(),(e*h).mean(),[round(v['loss'][0],4) for v in z['cost']['metrics'].values()],z['cost']['diff']['eR-scaled_e'])
    # Scaling the horizon to [0,1] preserves AUC; no probability interpretation.
    for label,target in [('three_plus',n>=3),('correct',y),('full_fail',(n==4)*(1-y))]:
        m=panel.run(target.mean(1),dict(R=h/4,e=e,eR=e*h/4),[])
        z[label]={k:v['auc'] for k,v in m['metrics'].items()}
        z[label]['events']=int(target.sum())
        print(label,z[label]['events'],*[k+str(np.round(z[label][k],3)) for k in ['R','e','eR']])
    J=np.where((n==4).any(1))[0]
    v=np.array([1-y[i,n[i]==4].mean() for i in J])
    z['fail_given_full']=dict(families=len(J),draws=int((n==4).sum()),auroc=Panel(a,J).run(v,dict(R=h[J]/4),[])['metrics']['R']['auc'])
    print(z['fail_given_full'])
(p/'horizon.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
