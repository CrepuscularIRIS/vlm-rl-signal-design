"""Summaries of the five checkpoints under the same B5 protocol."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
x=pd.read_csv(D/'paired.csv',keep_default_na=False)
arms=dict(A='A51',B='B51',I='Immediate',D='Delay',P='PositiveDelay')
def save(name,rows):
    pd.DataFrame(rows).to_csv(D/name,index=False,float_format='%.9g')
def summarize(g,b):
    for k,m in arms.items():
        y=g[k+'_correct'];c=g[k+'_crops'];e=g[k+'_end']
        assert y.isin([0,1]).all() and c.between(0,5).all()
        counts=c.value_counts(normalize=True)
        yield dict(benchmark=b,arm=m,n=len(g),correct=y.sum(),accuracy=y.mean(),crops=c.mean(),tokens=g[k+'_gen_tokens'].mean(),
                   zero=(c==0).sum(),full=(c==5).sum(),unanswered=(e!='answer').sum(),truncated=(e=='truncated').sum(),
                   entropy=-(counts*np.log(counts)).sum())
assert len(x)==8296 and x.benchmark.nunique()==9
boards=list(x.groupby('benchmark'))
save('scores.csv',[r for b,g in boards+[('Micro',x)] for r in summarize(g,b)])
# Joint sampling of image clusters within benchmark, including all variants of each sampled image.
def contrast(g,k):
    return np.column_stack([g.P_correct-g[k+'_correct'],g.P_crops-g[k+'_crops']])
def paired(b,g,k,sim,point):
    dy=contrast(g,k)[:,0]
    lo,hi=np.quantile(sim,[.025,.975],axis=0)
    return dict(benchmark=b,reference=arms[k],n=len(g),gained=(dy>0).sum(),lost=(dy<0).sum(),
                pp=point[0]*100,lo_pp=lo[0]*100,hi_pp=hi[0]*100,
                crops=point[1],lo_crops=lo[1],hi_crops=hi[1])
comp=[]
rng=np.random.default_rng(20261225)
sims=[];pt=[]
for b,g in boards:
    delta=np.hstack([contrast(g,k) for k in 'ABID'])
    v=pd.DataFrame(delta).assign(n=1).groupby(g.family.to_numpy()).sum().to_numpy()
    z=np.concatenate([v[rng.integers(0,len(v),(100,len(v)))].sum(axis=1) for _ in range(50)])
    sims.append(z);pt.append(v.sum(0))
    for j,k in enumerate('ABID'):
        s=slice(j*2,j*2+2)
        comp.append(paired(b,g,k,z[:,s]/z[:,[-1]],delta[:,s].mean(0)))
for t,label in [(np.stack(sims),'Macro'),(np.stack(sims),'Micro')]:
    p=np.stack(pt)
    if label=='Macro':
        sim=(t[:,:,:-1]/t[:,:,-1:]).mean(0)
        point=(p[:,:-1]/p[:,[-1]]).mean(0)
    else:
        sim=t.sum(0)[:,:-1]/t.sum(0)[:,[-1]]
        point=p.sum(0)[:-1]/p.sum(0)[-1]
    for j,k in enumerate('ABID'):
        s=slice(j*2,j*2+2)
        comp.append(paired(label,x,k,sim[:,s],point[s]))
save('contrasts.csv',comp)
h=x[x.P_hit>=0]
assert len(h)==941 and h.family.nunique()==790
def coverage(b,g,k):
    t=g[k+'_hit']; y=g[k+'_correct']; c=g[k+'_crops']
    assert t.between(0,c).all()
    miss=(t!=1)&(c>0)
    return dict(benchmark=b,arm=arms[k],n=len(g),first=(t==1).sum(),by2=t.between(1,2).sum(),
                ever=(t>0).sum(),ever_correct=y[t>0].sum(),miss_first=miss.sum(),
                recrop=(miss&(c>=2)).sum(),late=(t>1).sum(),late_correct=y[t>1].sum(),
                no_hit_correct=y[t==0].sum(),correct=y.sum())
cov=[coverage(b,g,k) for b,g in list(h.groupby('benchmark'))+[('pooled',h)] for k in arms]
for k in 'ABID':
    both=h[(h.P_crops>0)&(h[k+'_crops']>0)&(h.P_hit!=1)&(h[k+'_hit']!=1)]
    cov.extend(coverage('both_miss_'+arms[k],both,a) for a in (k,'P'))
save('coverage.csv',cov)
rows=[]
for (b,kind),g in x[x.hr_item>=0].groupby(['benchmark','hr_type']):
    for k,m in arms.items():
        s=g.groupby('hr_item')[k+'_correct']
        assert s.size().eq(4).all() and len(g)==400
        rows.append(dict(benchmark=b,kind=kind,arm=m,n=len(g),correct=g[k+'_correct'].sum(),items=s.ngroups,all4=(s.sum()==4).sum(),none4=(s.sum()==0).sum()))
save('hr.csv',rows)
print(pd.read_csv(D/'scores.csv').query('benchmark=="Micro"').round(3).to_string(index=False))
print(pd.DataFrame(comp).tail(8).round(3).to_string(index=False))
rows=[]
for b,g in boards+[('pooled',x)]+list(x[x.world_category!=''].groupby('world_category')):
    for metric,target in [('answer','answer'),('truncation','truncated')]:
        for (a,p),block in g.groupby([g.A_end.eq(target),g.P_end.eq(target)]):
            rows.append(dict(scope=b,event=metric,A=int(a),P=int(p),n=len(block),A_correct=block.A_correct.sum(),P_correct=block.P_correct.sum(),net=block.P_correct.sum()-block.A_correct.sum()))
save('endings.csv',rows)
s=[]
for k in ['A','P']:
    tr=x[x[k+'_end']=='truncated']
    assert tr[k+'_gen_tokens'].eq(8192).all()
    s.append(dict(arm=arms[k],tokens=x[k+'_gen_tokens'].mean(),median_tokens=x[k+'_gen_tokens'].median(),
         mean_last_turn=x[k+'_last_tokens'].mean(),mean_before_last=(x[k+'_gen_tokens']-x[k+'_last_tokens']).mean(),
         median_truncated_last_turn=tr[k+'_last_tokens'].median(),truncated=len(tr),repetition_in_truncation=tr[k+'_last_repeat'].sum()))
save('length.csv',s)
def estimate(name,g,a,p):
    m=pd.DataFrame({'a':a.astype(int),'p':p.astype(int),'n':1}).groupby(g.family).sum().to_numpy()
    samples=np.concatenate([m[rng.integers(0,len(m),(100,len(m)))].sum(axis=1) for _ in range(50)])
    lo,hi=np.percentile(100*(samples[:,1]-samples[:,0])/samples[:,2],[2.5,97.5])
    return dict(event=name,n=len(g),A=a.sum(),P=p.sum(),delta_pp=100*(p.mean()-a.mean()),lo=lo,hi=hi)
q=h[(h.A_hit!=1)&(h.P_hit!=1)&(h.A_crops>0)&(h.P_crops>0)]
z=h[(h.A_hit>0)&(h.P_hit>0)]
save('coverage_contrasts.csv',[
 estimate('first',h,h.A_hit==1,h.P_hit==1),estimate('ever',h,h.A_hit>0,h.P_hit>0),
 estimate('ever_and_right',h,(h.A_hit>0)&(h.A_correct==1),(h.P_hit>0)&(h.P_correct==1)),
 estimate('both_miss_then_cover',q,q.A_hit>1,q.P_hit>1),
 estimate('both_miss_then_cover_and_right',q,(q.A_hit>1)&(q.A_correct==1),(q.P_hit>1)&(q.P_correct==1)),
 estimate('both_miss_right',q,q.A_correct,q.P_correct),
 estimate('both_covered_right',z,z.A_correct,z.P_correct)])
score=pd.read_csv(D/'scores.csv')
micro=score[score.benchmark=='Micro'].set_index('arm')
micro['macro']=score[score.benchmark!='Micro'].groupby('arm').accuracy.mean()
micro.rename(columns={'accuracy':'micro'}).drop(columns='benchmark').to_csv(D/'overall.csv',float_format='%.9g')
