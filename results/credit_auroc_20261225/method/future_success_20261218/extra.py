from evaluate import evaluate,ci
from train import load,base,fit,behavior,expit,score,GroupKFold,wt
from future import predict
import numpy as np,json

def run():
    a,y,h,g,Y,N,lp,H,j=load()
    fam,src,uid=[np.array([r[k] for r in a]) for k in ['family','bench','uid']]
    G=np.array([[r['gold'],r['mc']] for r in a],float)
    L=behavior(np.array([r['lp'] for r in a]),np.array([r['temperature'] for r in a])[:,None])
    assert np.allclose(L[:,5:],np.array([r['p'] for r in a]))
    R=predict(h)['horizon'][:,None]
    oof=np.full(len(g),np.nan)
    for tr,va in GroupKFold(5).split(H,groups=g):
        oof[va]=np.clip(score(fit([H[tr]],N[tr],g[tr],True),H[va]),1,4)
    ix=j[j>=0]
    R[ix,0]=oof[j>=0]
    assert np.isfinite(R).all()
    X=dict(G=G,L=L,R=R,C=L[:,5:8].sum(1,keepdims=True))
    def blocks(name,index):return [X[k][index] for k in name]
    def model(name,idx,t):
        w=fit(blocks(name,idx),t,fam[idx])
        return w,expit(score(w,*blocks(name,slice(None))))
    out={};params={};fs={}
    for label,fn in [('Y',lambda n,w:w),('long_success',lambda n,w:int(n>=3 and w)),
                     ('long_failure',lambda n,w:int(n>=3 and not w))]:
        t=np.array([fn(y[i]['N'],y[i]['Y']) for i in ix])
        P={'mean':np.full(len(a),np.average(t,weights=wt(fam[ix])))}
        for name in ('G','R','LR','GL','GR','GLR','GCR'):
            params[label+'_'+name],P[name]=model(name,ix,t)
        if label=='Y':fs=P
        out[label]={}
        for tag in ['natural','SG16']:
            vals={}
            for i,r in enumerate(a):
                if not (r['split']=='natural' if tag=='natural' else r['split']=='panel' and r['readout']==tag):continue
                v=[fn(n,w) for n,w in (y[i]['draws'] or [[y[i]['N'],y[i]['Y']]]) if n>0]
                if v:vals[i]=v
            k=np.array(list(vals))
            pairs=[('GLR',v) for v in ('GL','GR','R','LR','mean','G','GCR')]+[('GR','G'),('GL','G'),('GR','R'),('GR','mean'),('GCR','GR')]
            res=evaluate(k,list(vals.values()),{name:p[k] for name,p in P.items()},fam,src,uid,pairs)
            out[label][tag]=res
            if label=='Y':
                ref=json.loads((base/'metrics.json').read_text())['tests'][tag]['all']
                assert res['metrics']['GLR']==ref['metrics']['base']
            print(label,tag,'AUC/Brier',[(name,round(m['auc'][0],3),round(m['brier'][0],3)) for name,m in res['metrics'].items()])
            for name in ['GLR-GR','GLR-GL','GLR-LR','GR-R','GR-G']:
                print(name,np.round(res['diff'][name],4))
    stop=np.array([i for i,r in enumerate(a) if r['split']=='fit' and y[i]['N']==0])
    assert len(stop)==626 and not set(fam[stop])&{r['family'] for r in a if r['split']!='fit'}
    out['transfer']={}
    for name in ('G','GL'):
        params['stop_'+name],s=model(name,stop,np.array([y[i]['Y'] for i in stop]))
        for tag in ('SFT','A','B'):
            idx=np.array([i for i,r in enumerate(a) if r['split']=='panel' and r['readout']==tag and any(n>0 for n,w in y[i]['draws'])])
            assert len(set(fam[idx]))==len(idx)
            diff=np.array([np.mean([w for n,w in y[i]['draws'] if n>0])-np.mean(y[i]['force']) for i in idx])
            gap=fs[name][idx]-s[idx]
            delta=(gap-diff)**2-diff**2
            b=np.random.default_rng(20261218).integers(len(idx),size=(10000,len(idx)))
            centered=(gap-diff)**2-(gap.mean()-diff)**2
            out['transfer'][tag+'_'+name]=dict(n=len(idx),centered_delta=ci(centered.mean(),centered[b].mean(1)),target=diff.mean(),prediction=gap.mean(),
                    mse0=np.mean(diff**2),mse=np.mean((gap-diff)**2),delta=ci(delta.mean(),delta[b].mean(1)))
            print(tag,name,'target/pred/dMSE',np.round([diff.mean(),gap.mean(),*out['transfer'][tag+'_'+name]['delta']],4))
    np.savez_compressed(base/'extra.npz',**params)
    (base/'extra.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
