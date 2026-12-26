"""Read-only replay of existing H1 scores and heads. No fitting."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from suite import Panel, behavior, score
base=Path(__file__).resolve().parent.parent
suite=base/'probe_suite_20261218'
def read(p):return [json.loads(l) for l in p.open()]
states={r['key']:r for r in read(base/'state_bank_20261218/bank/state.jsonl')}
rows=read(suite/'scores.jsonl')
par=np.load(suite/'additional.npz')
results={}
for model in ['B','A','SFT','SG16','natural']:
    d=[r for r in rows if r['model']==model]
    a=[states[r['key']] for r in d]
    assert len(d)==(486 if model=='natural' else 152)
    assert all(r['depth']==1 and r['budget']==4 and r['family']==v['family'] and r['gold']==v['gold'] for r,v in zip(a,d))
    p=Panel(a,np.arange(len(d)))
    obs=[r['actual'] for r in d]
    assert all(len(o)==(1 if model=='natural' else 8) for o in obs)
    n,y=np.mean(obs,axis=1).T
    G=np.array([[r['gold'],r['mc']] for r in a])
    L=behavior(np.array([r['lp'] for r in a]),np.array([r['temperature'] for r in a])[:,None])
    e=np.array([r['p_continue'] for r in a])
    R=np.array([r['R'] for r in d])
    V=expit(score(par['V_G'],G))
    assert np.allclose(V,[r['S_G']+r['permission'] for r in d])
    GL=expit(score(par['V_GL'],G,L))
    def avg(x):return float((p.A@x).mean())
    # descriptive constant and best scale on e for the evaluation set, not deployable
    const=avg(n)
    scale=avg(n*e)/avg(e*e)
    res=results[model]={}
    res['whole_success']=p.run(y,dict(rawG=G[:,0],V_G=V,V_GL=GL,constant=avg(y)),[('V_G','rawG'),('V_GL','V_G'),('rawG','constant')])
    res['whole_cost']=p.run(n,dict(eR=e*R,e_scaled=scale*e,R=R,constant=const),[('eR','constant'),('eR','e_scaled')],True)
    if model in ['B','SFT','A']:
        s=np.array([np.mean(r['forced']) for r in d])
        res['forced']=p.run(s,dict(rawG=G[:,0],constant=avg(s)),[('rawG','constant')])
        hard=np.where(s==0)[0]
        res["whole_success_f4miss"]=Panel(a,hard).run(y[hard],dict(rawG=G[hard,0],V_G=V[hard],V_GL=GL[hard]),[])
        for mc in (0,1):
            ix=np.where(G[:,1]==mc)[0]
            res['forced_mc'+str(mc)]=Panel(a,ix).run(s[ix],dict(rawG=G[ix,0]),[])
        assert abs(avg(y-s)-avg([np.mean([t for n,t in r['actual']])-np.mean(r['forced']) for r in d]))<1e-8
    for k,v in res.items():
        print(model,k,v['states'],round(v['truth'][0],3),*[f"{j} {m['pred']:.3f}/{(m.get('auc') or [np.nan])[0]:.3f}/{m['loss'][0]:.3f}" for j,m in v['metrics'].items()])
    print('cost vs scaled e',res['whole_cost']['diff']['eR-e_scaled'])
Path(__file__).with_name('results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
