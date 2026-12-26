"""Offline frozen state bank. The only fit inputs are the SG16 training-source rows."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from scipy.special import expit
from behavior import behavior,WORDS

root=Path(__file__).resolve().parent
cc=root.parents[1]/'ideaspark_run/condition-continue-credit'
out=root/'bank'
out.mkdir(exist_ok=True)
sg=root.parent/'sg16_internal_readout_20261218'
drift=root.parent/'probe_drift_20261218'
refs=cc/'signed_gold_8_20261218_v1/recovery16'
src={}
def track(path):
    src[str(path.relative_to(root.parents[1]))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path
def loadk():
    panel=defaultdict(list)
    for k in ('SFT','A','B'):
        base=(cc/'behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204' if k=='SFT' else cc/'v6_min_training_20261206/step16_audit/baselines')
        rc=json.loads(track(base/f'results/{k}_receipt.json').read_text())
        assert rc['prefix_match'] and rc['strict_double_score']
        for s in track(base/f'results/{k}.jsonl').open():
            r=json.loads(s)
            if r['arm'] in ('F','K'):
                panel[k,r['uid'],r['arm']].append(r)
    return panel,json.loads(track(refs/'k8_compact16.json').read_text())
def records():
    panel,sgk=loadk()
    for folder in (sg,drift):
        for i in range(4):
            with np.load(track(folder/f'r{i}.npz')) as z:
                for j,(r,h) in enumerate(zip(json.loads(str(z['meta'])),z['h'],strict=True)):
                    if folder==sg and not r['step']:continue # panel already in drift
                    tag=r.get('tag','SG16')
                    split={15:'fit',16:'fit',17:'natural',0:'panel'}[r['step']]
                    temp=.7 if split=='panel' else 1.
                    bh=behavior(r['lp'],temp,r['G'],r.get('lp0'))
                    assert abs(bh['mass']-r['mass'])<1e-5
                    key=f"{tag}/{split}/{r['step']}/{r['uid']}/{r['i']}"
                    a=dict(key=key,readout=tag,step=r['step'],uid=r['uid'],sample=r['i'],family=r['family'],bench=r['bench'],split=split,
                           depth=1,budget=4,temperature=temp,prefix=r.get('prefix'),length=r['length'],vis=r['vis'],mc=r['mc'],gold=r['G'],
                           source=f"{folder.name}/r{i}.npz#{j}",**bh)
                    y=dict(key=key,word=r.get('word'),Y=r['Y'],N=r['N'],S=r['S'],force=None,draws=None)
                    if split=='panel':
                        if tag=='SG16':
                            draws=[[n,v] for v,n,_ in sgk[r['uid']]['SG16']]
                        else:
                            def select(arm,n):
                                z=sorted(panel[tag,r['uid'],arm],key=lambda d:d['rep'])
                                assert len(z)==n==len(set(d['rep'] for d in z)) and all(d['natural_prefix']==r['prefix'] for d in z)
                                return z
                            force=select('F',4)
                            assert all(d['new_crops']==0 for d in force)
                            y.update(force=[d['Y'] for d in force],force_retry=sum(d['prefill_retry'] is not None for d in force))
                            natural=select('K',8)
                            assert all(d['prefix']==r['prefix'] for d in natural)
                            draws=[[d['new_crops'],d['Y']] for d in natural]
                        assert sorted(d[0] for d in draws)==sorted(r['counts']) and np.mean([d[1] for d in draws])==r['Y']
                        y['draws']=draws
                    yield a,h,y

def dump(filename,arr):
    (out/filename).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in arr))
def build():
    rows,h,labels=zip(*records())
    assert len(set(x['key'] for x in rows))==len(rows)==2067
    h=np.stack(h)
    assert h.shape==(2067,2,2560) and np.isfinite(h).all()
    np.savez_compressed(out/'hidden.npz',D=h[:,0],H=h[:,1],key=np.array([r['key'] for r in rows]))
    def col(k,data=rows):return np.array([x[k] for x in data])
    fit=col('split')=='fit'
    fam=col('family')
    assert not set(fam[fit])&set(fam[~fit])
    lp=col('lp')
    blocks={'B':np.column_stack([col('mc'),col('length'),col('vis')]),'L':lp-lp.mean(1,keepdims=True),
            'P':col('p'),'G':col('gold')[:,None],'D':h[:,0],'H':h[:,1]}
    models=['BLP','BLPH','BLPD','BGLP','BGLPH','H']
    Y,N,S=[col(k,labels) for k in ['Y','N','S']]
    # Targets for subsets use observed, not assigned, treatment.
    tasks={'natural_Y':(fit,Y),'cost':(fit,N),'full_budget':(fit,N==4),
           'answer_Y':(fit&(S==1),Y),'more_Y':(fit&(N>0),Y),'more_cost':(fit&(N>0),N),
           'one_more':(fit&(N>0),N==1),'one_more_correct':(fit&(N>0),(N==1)&(Y==1))}
    params={}
    scores=[dict(key=r['key']) for r in rows]
    folds=np.full(len(rows),-1)
    ids=np.flatnonzero(fit)
    for fold,(_,test) in enumerate(GroupKFold(5).split(ids,groups=fam[ids])):folds[ids[test]]=fold
    assert sum(folds>=0)==973
    for fold in [-1,0,1,2,3,4]:
        test=folds==fold
        ind=np.flatnonzero(test)
        for name,(valid,target) in tasks.items():
            tr=valid&~test
            assert not set(fam[tr])&set(fam[test])
            count=Counter(fam[tr])
            w=np.array([1/count[f] for f in fam[tr]])
            mu={};sc={}
            for k,v in blocks.items():
                z=StandardScaler().fit(v[tr].astype(float),sample_weight=w)
                mu[k]=z.mean_
                sc[k]=z.scale_*np.sqrt(np.average((z.transform(v[tr].astype(float))**2).sum(1),weights=w))
            for model in models:
                a=np.hstack([blocks[k] for k in model]).astype(float)
                mean=np.hstack([mu[k] for k in model]);scale=np.hstack([sc[k] for k in model])
                x=(a[tr]-mean)/scale
                cost=name.endswith('cost')
                reg=(Ridge(alpha=1,solver='cholesky') if cost else LogisticRegression(C=1,max_iter=500,tol=1e-7))
                reg.fit(x,target[tr],sample_weight=w)
                coef=reg.coef_.reshape(-1)/scale
                bias=float(np.asarray(reg.intercept_).item()-mean@coef)
                raw=a[test]@coef+bias
                value=np.clip(raw,int(name=='more_cost'),4) if cost else expit(raw)
                key=name+'__'+model
                if fold==-1:params[key]=np.r_[bias,coef]
                for i,val in zip(ind,value):
                    scores[i][key]=float(val)
                    scores[i]['fold']=fold
    dump('state.jsonl',rows);dump('labels.jsonl',labels);dump('probe.jsonl',scores)
    np.savez_compressed(out/'heads.npz',**params)
    manifest=dict(words=WORDS,models=models,train_counts={k:int(m.sum()) for k,(m,t) in tasks.items()},
                  train_families={k:len(set(fam[m])) for k,(m,t) in tasks.items()},sources=src,
                  totals=dict(Counter(col('split').tolist())),hidden_shape=list(h.shape))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest['totals'],manifest['train_counts'])
if __name__=='__main__':build()
