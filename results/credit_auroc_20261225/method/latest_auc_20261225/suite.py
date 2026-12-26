"""Matched family validation. No panel outcomes or predictions used for fitting."""
from pathlib import Path
import json,csv
from collections import Counter
import numpy as np
from scipy.special import expit
import sys
sys.path.insert(0,"../future_success_20261218")
from train import load,fit,behavior,score,wt
from future import predict,gold_readout
from sklearn.metrics import roc_auc_score

here=Path(__file__).resolve().parent
prev=here.parent/'future_success_20261218'
def ci(pt,boots):
    valid=boots[np.isfinite(boots)]
    if not np.isfinite(pt) or not len(valid):return None
    return [float(pt),*np.quantile(valid,[.025,.975])]
def sample(n):
    bs=np.random.default_rng(20261218).integers(n,size=(10000,n))
    w=np.zeros((10000,n))
    np.add.at(w,(np.arange(10000)[:,None],bs),1)
    return w
def draw_auc(y,s,w):
    y=np.asarray(y)
    numer=w*y
    denom=w*(1-y)
    if numer.sum()*denom.sum()==0:return None
    return roc_auc_score(np.r_[np.ones(len(s)),np.zeros(len(s))],np.tile(s,2),
                         sample_weight=np.r_[numer,denom])

class Panel:
    def __init__(self,states,ix):
        self.ix=np.asarray(ix)
        fam=[states[i]['family'] for i in ix]
        self.src=np.array([states[i]['bench'] for i in ix])
        f,inv,n=np.unique(fam,return_inverse=True,return_counts=True)
        self.A=(inv[None,:]==np.arange(len(n))[:,None])/n[:,None]
        self.b=sample(len(f))
        self.desc=dict(states=len(ix),families=len(f),sources=dict(Counter(self.src.tolist())),
                       source_weight={s:(self.A@(self.src==s)).mean() for s in np.unique(self.src)})
    def run(self,target,models,comp,continuous=False):
        A=self.A; b=self.b; nf=len(A); src=self.src
        y=np.asarray(target,float)
        assert np.isfinite(y).all() and len(y)==len(self.ix)
        w=A.mean(0)
        def interval(v):return ci(v.mean(),b@v/nf)
        out=dict(**self.desc,truth=interval(A@y),metrics={},diff={})
        losses={}
        if not continuous:
            assert ((y>=0)&(y<=1)).all()
            d=y[:,None]*(1-y)[None,:]
            den=A@d@A.T
            db=((b@den)*b).sum(1)
            same=src[:,None]==src[None,:]
            sd=(A@(d*same)@A.T).sum()
        for k,p in models.items():
            p=np.broadcast_to(p,y.shape)
            assert np.isfinite(p).all()
            loss=(p-y)**2+(0 if continuous else y*(1-y))
            losses[k]=A@loss
            by_src={}
            for s in sorted(set(src)):
                ix=src==s; ws=w[ix]/w[ix].sum()
                by_src[s]=dict(loss=ws@loss[ix],truth=ws@y[ix],pred=ws@p[ix],
                               auc=None if continuous else draw_auc(y[ix],p[ix],ws))
            m=dict(loss=interval(losses[k]),pred=w@p,mse_mean=w@((p-y)**2),
                   macro_loss=np.mean([v['loss'] for v in by_src.values()]),by_source=by_src)
            if not continuous:
                assert ((p>=0)&(p<=1)).all()
                wins=d*(.5+.5*np.sign(p[:,None]-p[None,:]))
                num=A@wins@A.T
                with np.errstate(invalid='ignore',divide='ignore'):
                    m['auc']=ci(num.sum()/den.sum(),((b@num)*b).sum(1)/db)
                m['same_source_auc']=(A@(wins*same)@A.T).sum()/sd if sd else None
                if m['auc'] is not None:assert abs(draw_auc(y,p,w)-m['auc'][0])<1e-9
            out['metrics'][k]=m
        for k,j in comp:
            out['diff'][k+'-'+j]=interval(losses[k]-losses[j])
        return out

def main():
    a,y,h,g,Y,N,lp,H,j=load()
    fit_idx=np.array([i for i,r in enumerate(a) if r['split']=='fit'])
    stop=np.array([i for i in fit_idx if y[i]['N']==0])
    cont=j[j>=0]
    assert len(stop)==626 and len(cont)==347
    family=np.array([r['family'] for r in a])
    assert not set(family[fit_idx])&{r['family'] for r in a if r['split']!='fit'}
    G=np.array([[r['gold'],r['mc']] for r in a],float)
    temp=np.array([r['temperature'] for r in a])
    logits=np.array([r['lp'] for r in a])
    L=behavior(logits,temp[:,None])
    p=predict(h);R=p['horizon']
    q=gold_readout(G[:,0],G[:,1],logits,temp,R)
    X=dict(G=G,L=L,R=R[:,None])
    def inputs(name,ix):return [X[t][ix] for t in name]
    pars=dict(np.load(prev/'extra.npz'))
    par={}
    def pred(k,name):return expit(score(pars[k+'_'+name],*inputs(name,slice(None))))
    def truth(ix):return np.array([y[i]['Y'] for i in ix])
    def avg(y,g):return np.average(y,weights=wt(g))
    def fixed(ix):return avg(truth(ix),family[ix])
    s0=fixed(stop);f0=fixed(cont);v0=fixed(fit_idx)
    s=pred('stop','G');f=pred('Y','G');gl=pred('Y','GL');sl=pred('stop','GL')
    assert np.allclose(q['gap_G'],f-s) and np.allclose(gl,q['F_GL'])
    for name in ['G','GL']:
        par['V_'+name]=fit(inputs(name,fit_idx),truth(fit_idx),family[fit_idx])
    V={k:expit(score(par['V_'+k],*inputs(k,slice(None)))) for k in ['G','GL']}
    par['horizon_L']=fit([behavior(lp,1.)],N,g,True)
    rL=np.clip(score(par['horizon_L'],L),1,4)
    np.savez_compressed(here/'additional.npz',**par)
    lf0=avg((N[:347]>=3)&(Y[:347]==0),g[:347])
    assert np.array_equal(cont,j[:347])
    support={}
    stats=dict(S=s0,F=f0,V=v0,length=avg(N,g),long_fail=lf0)
    results={};rows=[]
    for tag in ['SFT','A','B']:
        draws_new={(v['uid'],v['rep']):v for v in map(json.loads,open('records/results/'+tag+'.jsonl'))}
        for ii,w in enumerate(a):
            if w['split']!='panel' or w['readout']!=tag:continue
            group=[draws_new[w['uid'],j] for j in range(8)]
            assert all(r['prefix']==w['prefix'] for r in group)
            y[ii]['draws']=[[r['new_crops'],r['Y']] for r in group]
        out=results[tag]={}
        allix=np.array([i for i,r in enumerate(a) if (r['split']=='natural' if tag=='natural' else r['split']=='panel' and r['readout']==tag)])
        assert len(allix)==(486 if tag=='natural' else 152)
        draws={i:y[i]['draws'] or [[y[i]['N'],y[i]['Y']]] for i in allix}
        c={i:[(n,t) for n,t in z if n>0] for i,z in draws.items()}
        I=np.array([i for i in allix if c[i]])
        panel=Panel(a,I)
        def rates(fn):return np.array([np.mean([fn(n,t) for n,t in c[i]]) for i in I])
        F=rates(lambda n,t:t);cost=rates(lambda n,t:n)
        assert np.all((cost>=1)&(cost<=4))
        support[tag]=dict(all=len(allix),continued=len(I),deliveries=sum(len(c[i]) for i in I),
                          retry_histories=sum(bool(y[i].get('force_retry')) for i in allix))
        out['future']=panel.run(F,dict(GL=gl[I],G=f[I],rawG=G[I,0],H=p['F'][I],mean=f0,
                           GLR=q['F'][I]),[('GL',k) for k in ['mean','G','rawG','H']]+[('GLR','GL')])
        out['horizon']=panel.run(cost,dict(R=R[I],L=rL[I],mean=stats['length']),[('R','mean'),('R','L')],True)
        out['long_failure']=panel.run(rates(lambda n,t:n>=3 and t==0),dict(GLR=q['long_failure'][I],
                                    R=pred('long_failure','R')[I],mean=lf0),[('GLR','R'),('GLR','mean')])
        for k in range(1,5):
            length=p['length_only'][I,:k].sum(1) if k<4 else np.ones(len(I))
            given=p['by_k'][I,k-1]/p['F'][I] if k<4 else np.ones(len(I))
            out['efficient'+str(k)]=panel.run(rates(lambda n,t:n<=k and t==1),
                dict(GL=given*gl[I],H=p['by_k'][I,k-1],length=length*avg(Y,g),mean=avg((N<=k)&(Y==1),g)),
                [('GL','length'),('GL','mean'),('GL','H'),('H','length')])
        hasF=tag in ('SFT','A','B')
        if hasF or tag=='natural':
            J=allix if hasF else np.array([i for i in allix if not c[i]])
            S=np.array([np.mean(y[i]['force']) for i in J]) if hasF else truth(J)
            out['evidence']=Panel(a,J).run(S,dict(rawG=G[J,0],G=s[J],GL=sl[J],mean=s0),
                                                 [('rawG','mean'),('rawG','G'),('GL','G')])
        if hasF:
            S=np.array([np.mean(y[i]['force']) for i in I])
            res=(1-S)*F; reg=S*(1-F)
            assert np.allclose(res-reg,F-S)
            out['recovery']=panel.run(res,dict(G=(1-s[I])*f[I],onlyS=(1-s[I])*f0,
                onlyF=(1-s0)*f[I],mean=(1-s0)*f0,GL=(1-sl[I])*gl[I]),
                [('G',k) for k in ['mean','onlyS','onlyF','GL']])
            out['reverse']=panel.run(reg,dict(G=s[I]*(1-f[I]),mean=s0*(1-f0)),[('G','mean')])
            def gap(panel,x,t,sg,slg,constant):
                mean=(panel.A@sg[x]).mean()
                return panel.run(t,dict(G=sg[x],GL=slg[x],zero=0,train=constant,flat=mean),
                     [('G',k) for k in ['zero','train','flat']]+[('GL','zero')],True)
            out['gain']=gap(panel,I,F-S,f-s,gl-sl,f0-s0)
            natural=np.array([np.mean([t for n,t in draws[i]]) for i in allix])
            forced=np.array([np.mean(y[i]['force']) for i in allix])
            out['permission']=gap(Panel(a,allix),allix,natural-forced,V['G']-s,V['GL']-sl,v0-s0)
            no_retry=np.array([not y[i]['force_retry'] for i in I])
            out['gain_no_retry']=gap(Panel(a,I[no_retry]),I[no_retry],(F-S)[no_retry],f-s,gl-sl,f0-s0)
            z=S==0
            out['miss4']=Panel(a,I[z]).run(F[z],dict(G=f[I[z]],GL=gl[I[z]],rawG=G[I[z],0],mean=f0),
                                            [('G','mean'),('GL','G')])
            z=np.array([sum(y[i]['force'][:2])==0 for i in I])
            rest=np.array([np.mean(y[i]['force'][2:]) for i in I[z]])
            out['miss2']=gap(Panel(a,I[z]),I[z],F[z]-rest,f-s,gl-sl,f0-s0)
            out['miss2']['Fmean']=F[z].mean()
            out['miss2']['retrymean']=rest.mean()
        for i in allix:
            rows.append(dict(model=tag,key=a[i]['key'],family=family[i],source=a[i]['bench'],gold=G[i,0],
                         actual=y[i]['draws'] or draws[i],forced=y[i]['force'],retry=y[i].get('force_retry'),
                         S_G=s[i],F_G=f[i],F_GL=gl[i],R=R[i],risk=q['long_failure'][i],
                         recovery=(1-s[i])*f[i],gain=f[i]-s[i],permission=V['G'][i]-s[i],
                         efficient=(gl[i]*p['by_k'][i]/p['F'][i]).tolist()))
        print(tag,support[tag],flush=True)
    (here/'scores.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    (here/'metrics.json').write_text(json.dumps(dict(constants=stats,support=support,results=results),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

import csv
m=json.load(open("metrics.json"))["results"]
with (here/'metrics.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['panel','task','probe','states','families','target','prediction','AUROC','lo','hi','within_source_AUROC','Brier_or_MSE','lo','hi','macro_loss'])
    for tag,d in m.items():
        for task,t in d.items():
            for k,v in t['metrics'].items():
                w.writerow([tag,task,k,t['states'],t['families'],t['truth'][0],v['pred'],*(v.get('auc') or ['']*3),v.get('same_source_auc'),*v['loss'],v['macro_loss']])
