import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import brier_score_loss,roc_auc_score
from suite import here,prev
from budget import test

def read(name):return json.loads((here/name).read_text())
m=read('metrics.json')['results']
before=json.loads((prev/'metrics.json').read_text())['tests']
rows=list(map(json.loads,(here/'scores.jsonl').open()))
state={r['key']:r for r in map(json.loads,(prev.parent/'state_bank_20261218/bank/state.jsonl').open())}
assert len(rows)==len({r['key'] for r in rows})==1094
diff=np.load(here/'additional.npz')['V_G']-np.load(prev/'extra.npz')['stop_G']
print('V-S logit',diff)
def threshold(mc):return -(diff[0]+mc*diff[2])/diff[1]
checks={}
for tag,values in m.items():
    for goal,metric in [('future','GLR'),('future','H')]:
        a=values[goal]['metrics'][metric];b=before[tag]['all']['metrics']['base' if metric=='GLR' else 'F']
        assert np.isclose(a['auc'][0],b['auc'][0]) and np.isclose(a['loss'][0],b['brier'][0])
    data=[v for v in rows if v['model']==tag]
    for v in data:
        v['mc']=state[v['key']]['mc']
        assert (v['permission']>0)==(v['gold']<threshold(v['mc']))
        assert all(0<=n<=4 and t in (0,1) for n,t in v['actual'])
        assert np.all(np.diff(v['efficient'])>=0) and np.isclose(v['efficient'][-1],v['F_GL'])
    if tag in ('natural','SG16'):continue
    recovery=[];w=[];p=[]
    assert len(set(v['family'] for v in data))==152
    for v in data:
        if not any(n for n,t in v['actual']):continue
        pairs=[(1-z)*t for z in v['forced'] for n,t in v['actual'] if n>0]
        recovery+=pairs;w+=[1/len(pairs)]*len(pairs);p+=[v['recovery']]*len(pairs)
    rec=values['recovery']['metrics']['G']
    assert np.isclose(roc_auc_score(recovery,p,sample_weight=w),rec['auc'][0])
    assert np.isclose(brier_score_loss(recovery,p,sample_weight=w),rec['loss'][0])
    strata=test([dict(v,source=v['source']+str(v['mc'])) for v in data])['positive']
    print(tag,'strata',np.round(strata['vs_match_crops'],4))
    assert np.isclose(strata['accuracy'],read('budget.json')[tag]['positive']['accuracy'])
    checks[tag]=dict(source_type=strata)
    for k in ['mc','source']:
        checks[tag][k]={}
        for g in sorted({v[k] for v in data}):
            ix=[v for v in data if v[k]==g]
            no=[v for v in ix if v['permission']<=0]
            gain=sum(np.mean(v['forced'])-np.mean([t for n,t in v['actual']]) for v in no)
            saved=sum(np.mean([n for n,t in v['actual']]) for v in no)
            z=dict(n=len(ix),blocked=len(no),delta=gain/len(ix),saved=saved/len(ix))
            checks[tag][k][str(g)]=z
            print(k,g,len(ix),len(no),round(gain/len(ix),4),round(saved/len(ix),4))
        assert np.isclose(sum(v['n']*v['delta'] for v in checks[tag][k].values())/152,strata['vs_natural'][0])
checks['threshold']=[threshold(0),threshold(1)]
(here/'strata.json').write_text(json.dumps(checks,indent=2,allow_nan=False)+'\n')
with (here/'metrics.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['panel','task','probe','states','families','target','prediction','AUROC','lo','hi','within_source_AUROC','Brier_or_MSE','lo','hi','macro_loss'])
    for tag,d in m.items():
        for task,t in d.items():
            for k,v in t['metrics'].items():
                w.writerow([tag,task,k,t['states'],t['families'],t['truth'][0],v['pred'],*(v.get('auc') or ['']*3),v.get('same_source_auc'),*v['loss'],v['macro_loss']])
print('PASS: 1094 unique states, all cumulative probabilities, prior scores, G thresholds, independent recovery products, budget sums')
