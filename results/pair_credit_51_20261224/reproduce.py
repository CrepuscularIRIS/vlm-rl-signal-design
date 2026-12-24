"""Recompute matched B11 scores, bootstrap intervals and curve inputs from public rows."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
D=Path(__file__).resolve().parent/'data'
def save(df,f):
    df.to_csv(D/f,index=False,float_format='%.10g')
def main():
    t=pd.read_csv(D/'training.csv')
    b0=pd.read_csv(D/'b0.csv')
    meta=json.loads((D/'provenance.json').read_text())
    for k in ('cases','split','settings'):
        assert meta['immediate'][k]==meta['delay'][k]
    for a,x in pd.concat([b0,t]).groupby('arm'):
        assert list(x.step)==list(range(1,52)) and x.n.tolist()==[2048]*50+[1536]
        counts=x[[f'n{k}' for k in range(6)]].to_numpy()
        assert (counts.sum(1)==x.n).all() and (counts@np.arange(6)==x.crops).all()
        p=counts/x.n.to_numpy()[:,None]
        assert np.allclose(-(p*np.log(p.clip(1e-300))).sum(1),x.entropy_C)
        assert np.allclose(x.correct/x.n,x.reward) and np.allclose(x.crops/x.n,x.mean_crops)
        assert np.isfinite(x[['entropy_loss','grad_norm','pg_loss']]).all().all()
        if a=='B0':continue
        freq=x[[f'freq{k}' for k in range(1,9)]].to_numpy()
        v=np.arange(1,9)/8
        assert (freq@np.arange(1,9)==x.n).all()
        assert np.allclose(-(freq@(v*np.log(v)))/(x.n/8),x.entropy_C_given_q)
        assert (x.transfers==(x.selected if a=='delay' else 0)).all()
        assert np.allclose(x.mass,x.selected,atol=0.0004*x.selected)
        assert np.allclose(x.caption_l1+x.source_l1+x.box_l1,x.mass)
        assert (x.caption_tokens+x.source_tokens+x.box_tokens==x.process_tokens).all()
        assert (x.all_correct+x.all_wrong+x.mixed==x.n//8).all()
        ck=meta[a]['train']
        assert ck['correct']==x.correct.sum() and ck['process_tokens']==x.process_tokens.sum()
    f=t[t.arm=='delay'].set_index('step');g=t[t.arm=='immediate'].set_index('step')
    save((f.drop(columns='arm')-g.drop(columns='arm'))[['reward','mean_crops','entropy_loss','entropy_C','entropy_C_given_q','grad_norm','selected','process_tokens']].reset_index(),'training_diff.csv')
    u=pd.read_csv(D/'paired.csv')
    assert len(u)==8296 and u.benchmark.nunique()==9
    arms=['A51','B51','immediate','delay']
    M=u[[a+'_'+k for a in arms for k in ('correct','crops')]].to_numpy().reshape(-1,4,2)
    assert np.isin(M[:,:,0],[0,1]).all() and np.isin(M[:,:,1],range(12)).all()
    rng=np.random.default_rng(20261224)
    macro=[]; sims=[]; summary=[];delta=[]
    counts=[]
    def summarize(name,X,point,draws):
        for j,a in enumerate(arms):
            summary.append(dict(benchmark=name,arm=a,n=len(X),correct=int(X[:,j,0].sum()),accuracy=point[j,0],mean_crops=point[j,1]))
        for j,k in ((3,2),(3,1),(3,0),(2,1),(2,0)):
            diff=point[j]-point[k]
            lo,hi=np.quantile(draws[:,j]-draws[:,k],[.025,.975],axis=0)
            v=X[:,j,0]-X[:,k,0]
            delta.append(dict(benchmark=name,arm=arms[j],reference=arms[k],gain=int((v>0).sum()),loss=int((v<0).sum()),
                delta_pp=100*diff[0],lo_pp=100*lo[0],hi_pp=100*hi[0],delta_crops=diff[1],lo_crops=lo[1],hi_crops=hi[1]))
    for name in sorted(u.benchmark.unique()):
        X=M[u.benchmark==name]
        point=X.mean(0)
        draws=np.concatenate([X[rng.integers(0,len(X),(100,len(X)))].mean(1) for _ in range(100)])
        summarize(name,X,point,draws)
        macro.append(point);sims.append(draws);counts.append(len(X))
    summarize('Macro',M,np.mean(macro,0),np.mean(sims,0))
    summarize('Micro',M,M.mean(0),np.average(sims,axis=0,weights=counts))
    save(pd.DataFrame(summary),'scores.csv');save(pd.DataFrame(delta),'paired_diff.csv')
    print(pd.DataFrame(delta).query('benchmark=="Macro"').round(3).to_string(index=False))
if __name__=='__main__':main()
