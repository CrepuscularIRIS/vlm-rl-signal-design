"""Rebuild the independent next-action diagnostics and the B11 crop distributions."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent/'data'
def write(rows,filename):
    pd.DataFrame(rows).to_csv(D/filename,index=False,float_format='%.10g')
def ground(n):
    u=pd.read_csv(D/f'guidance{n}.csv')
    arms=['a51','b51'] if n==152 else ['sft','std','a51','b51','ron','roff','glm','ds']
    cols=['immediate','real','control','guidance','gain','real_crop','control_crop','real_obs1','control_obs1']
    assert len(u)==len(arms)*n and not u.duplicated(['family','tag']).any()
    assert u.groupby('family').immediate.nunique().eq(1).all()
    assert np.allclose(u.real-u.control,u.guidance) and np.allclose(u.real-u.immediate,u.gain)
    for s in ('real','control'):
        assert np.allclose(u[s+'_crop']+u[s+'_STOP']+u[s+'_INVALID'],1)
    x=np.stack([u[u.tag==a].sort_values('family')[cols].to_numpy() for a in arms],axis=1)
    src=u[u.tag=='a51'].sort_values('family').source.to_numpy()
    assert x.shape==(n,len(arms),len(cols)) and len(set(src))==5
    rng=np.random.default_rng(20261222)
    sims=np.zeros((10000,len(arms),len(cols)))
    means=[]
    for s in sorted(set(src)):
        v=x[src==s]
        means.append(v.mean(0))
        if n==152:
            m=len(v)
            w=rng.multinomial(m,np.ones(m)/m,size=len(sims))
            sims+=(w@v.reshape(m,-1)).reshape(sims.shape)/m
    point=np.mean(means,axis=0)
    if n==152:
        arms.append('b_minus_a')
        point=np.vstack([point,point[1]-point[0]])
        sims=np.concatenate([sims,sims[:,1:2]-sims[:,0:1]],axis=1)/5
    rows=[]
    for i,a in enumerate(arms):
        for j,k in enumerate(cols):
            r=dict(tag=a,metric=k,mean=point[i,j])
            if n==152:r['lo'],r['hi']=np.quantile(sims[:,i,j],[.025,.975])
            rows.append(r)
    write(rows,f'guidance{n}_summary.csv')
def xgroups(z):
    yield 'pooled',z
    yield from z.groupby('benchmark')
def crops():
    x=pd.read_csv(D/'paired.csv')
    rows=[]
    for b in sorted(x.benchmark.unique())+['pooled']:
        for a in ['A51','B51','immediate','delay']:
            c=x[a+'_crops'] if b=='pooled' else x.loc[x.benchmark==b,a+'_crops']
            counts=np.bincount(c,minlength=12)
            p=counts[counts>0]/len(c)
            rows.append(dict(benchmark=b,arm=a,n=len(c),mean=c.mean(),ge6=(c>=6).mean(),
                             full11=(c==11).mean(),entropy=-(p*np.log(p)).sum(),
                             gen_tokens=x.loc[c.index,a+'_gen_tokens'].mean(),
                             answer=(x.loc[c.index,a+'_end']=='answer').sum(),
                             zero_answer=(x.loc[c[c==0].index,a+'_end']=='answer').sum(),
                             **{f'n{i}':v for i,v in enumerate(counts)}))
    write(rows,'b11_crops.csv')
    z=x.assign(i_zero=x.immediate_crops.eq(0),d_zero=x.delay_crops.eq(0))
    keys=['i_zero','d_zero']
    def cross(df):
        return df.groupby(keys).agg(n=('benchmark','size'),i_correct=('immediate_correct','sum'),
                                    d_correct=('delay_correct','sum')).reset_index()
    write(pd.concat([cross(g).assign(benchmark=b) for b,g in xgroups(z)]),'zero_crop.csv')
if __name__=='__main__':
    ground(5)
    ground(152)
    crops()
