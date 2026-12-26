from nine_table import *
from estimate import family_auc
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
rng=np.random.default_rng(93125);B=5000
d=pd.read_csv('forks.csv',float_precision='round_trip')
d['route']=(d.ctrl_crop-d.real_crop)/4
d['delta_ok']=(d.real_ok-d.ctrl_ok)/4
d['both_sign']=((d.la!=0)&(d.lb!=0))
d['gap']=(d.la-d.lb).abs()
d['same_direction']=np.sign(d.la)==np.sign(d.lb)
d['mismatch']=np.where(d.Y==1,-d.L,d.L)
d['first_half']=np.where(d.Y==1,-d.la,d.la)
d['last_half']=np.where(d.Y==1,-d.lb,d.lb)
d['joint_only']=d.real_crop+d.ctrl_crop==8
def diffs(i):
 q=get('forks',int(i))['rows'];y=np.asarray([a['Y'] for a in q]);return y[:4]-y[4:]
obs=np.stack([diffs(i) for i in d.i]);assert np.allclose(obs.mean(1),d.L)
ix,fam=pd.factorize(d.fam)
# Bayesian bootstrap. Weights shared for every analysis of a source image.
w=rng.exponential(size=(B,len(fam)))[:,ix]
sign=rng.choice([-1,1],size=(B,len(fam),4)).astype(np.int8)
noise=(obs[None,:,:]*sign[:,ix,:]).mean(2)
def perm(v,y):
 ranks=rankdata(v);m=y.sum(1)
 return np.divide(y@ranks-m*(m+1)/2,m*(len(v)-m),out=np.full(len(m),np.nan),where=(m>0)&(m<len(v)))
def CI(v):return np.nanquantile(v,[.025,.975])
res=[];gap=[]
def summarize(x,name):
    p=x[x.both_sign]
    stats=[]
    for b,g in x.groupby('bench'):
        a=w[:,g.index];z=g[['L','route','delta_ok']].values
        stats.append((z.mean(0),a@z/a.sum(1,keepdims=True)))
    vals=np.mean([t[0] for t in stats],0);boot=np.mean([t[1] for t in stats],0)
    rec=dict(scope=name,n=len(x),families=x.fam.nunique(),both=len(p),agree=int(p.same_direction.sum()),sens=int((x.L!=0).sum()),plus=int((x.L>0).sum()),minus=int((x.L<0).sum()))
    for j,key in enumerate(['L','extra_continue_swap','valid_delta']):
        lo,hi=CI(boot[:,j]);rec.update({key:vals[j],key+'_lo':lo,key+'_hi':hi})
    gap.append(rec)
    for label,op in [('sensitive',lambda a:a!=0),('positive',lambda a:a>0),('negative',lambda a:a<0),('direction',lambda a:a>0),('mis',lambda a:a>0),('mis_nonzero',lambda a:a>0),('mis_half1',lambda a:a>0),('mis_half2',lambda a:a>0)]:
        q=x.copy();f='L'
        if label.startswith('mis'):
            q=q[q.mixed==1];f={'mis_half1':'first_half','mis_half2':'last_half'}.get(label,'mismatch')
        if label in ['direction','mis_nonzero']:q=q[q.L!=0]
        q=q.assign(target=op(q[f]).astype(int))
        est=[];weighted=[];null=[];used=0
        for b,g in q.groupby('bench'):
            if g.target.nunique()!=2:continue
            used+=len(g)
            a=[];bs=[]
            for code in ['U','G','dG','stop']:
                val,boot=family_auc(g,code,True,(list(g.fam.unique()),w[:,g.drop_duplicates('fam').index]))
                assert abs(val-roc_auc_score(g.target,g[code]))<1e-10
                a.append(val);bs.append(boot)
            est.append(a);weighted.append(np.stack(bs))
            if label not in ['direction','mis_nonzero','mis_half1','mis_half2']:
                h=noise[:,g.index]
                if label=='mis':h=h*(1-2*g.Y.to_numpy())
                null.append(perm(g.U.to_numpy(),op(h)))
        if not est:continue
        pt=np.mean(est,0);bts=np.mean(weighted,0)
        r=dict(scope=name,target=label,n=len(q),used=used,pos=q.target.sum(),benches=len(est),min_b=np.min(np.array(est)[:,0]),max_b=np.max(np.array(est)[:,0]))
        for j,key in enumerate(['U','G','dG','stop','U_G']):
            if key=='U_G':v=pt[0]-pt[1];bs=bts[0]-bts[1]
            else:v=pt[j];bs=bts[j]
            lo,hi=CI(bs);r.update({key:v,key+'_lo':lo,key+'_hi':hi})
        if len(est)>1:
            drop=(np.array(est)[:,0].sum()-np.array(est)[:,0])/(len(est)-1)
            r.update(omit_min=min(drop),omit_max=max(drop))
        if null:
            # Preserve each position's observed degree of disagreement. Only the signs are flipped.
            n=np.mean(null,0);valid=n[np.isfinite(n)]
            if len(valid)>50:
                lo,hi=CI(valid);r.update(null_avg=valid.mean(),null_lo=lo,null_hi=hi,valid=len(valid))
        res.append(r)
for key,q in [('all',d),('removed',d[d.k==2]),('mixed_ok',d[(d.mixed==1)&(d.Y==1)]),('mixed_fail',d[(d.mixed==1)&(d.Y==0)]),('fail_removed',d[(d.mixed==1)&(d.Y==0)&(d.k==2)]),('fail_allcrop',d[(d.mixed==1)&(d.Y==0)&d.joint_only]),('all_crops',d[d.joint_only]),('clean',d[d.real_ok+d.ctrl_ok==8])]:
 summarize(q,key)
pd.DataFrame(res).to_csv('noise.csv',index=False)
pd.DataFrame(gap).to_csv('fork_deltas.csv',index=False)
