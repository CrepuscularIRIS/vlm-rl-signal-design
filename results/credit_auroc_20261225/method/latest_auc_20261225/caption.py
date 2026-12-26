"""Archived B16 / text / SEU diagnostic only. No model calls."""
from pathlib import Path
from collections import Counter
import json,hashlib,ast
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
O=Path(__file__).resolve().parent
D=O.parents[1]/'ideaspark_run/condition-continue-credit'
G=D/'gold_condition_20261212'
V=D/'gold_visual_20261212'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lookup={}
refs={(r.uid,r.rep,r.k):dict(Y=r.y,before=r.before,after=r.after,drop=False)for r in pd.read_csv('F4.csv').itertuples()}
for f in Path('records/rows').glob('*.json'):
 q=read(f);q['idx']={(r['rep'],r['k']):r for r in q['records']};lookup[q['uid']]=q
meta={(r['u'],r['i'],r['k']):r for r in read(V/'events.json')}
def events():
 for f in Path('records/vis').glob('*.json'):
    blob=read(f);u=blob['job']['uid']
    for z in blob['rows']:
        i,k=z['i'],z['k']
        x={**meta[u,i,k],**z};q=lookup.get(u)
        if x['panel']=='train':
            a=q['idx'][i,k-1]
            x.update(pre=a,caption=a['insert'])
            e=refs[u,i,k];x['d']=e['after']-e['before']
        yield x
def prob(r,j):
    v=np.asarray(r['opt'],float)
    p=np.exp(v-v.max())
    return p[j]/sum(p)
def winner(r,j):
    v=np.asarray(r['opt'],float)
    return -1 if sum(v==v.max())!=1 else int(v.argmax()==j)
def scores(v):
    a,b,c,d,e=v
    return dict(pre=a,mid=b,post=e,round=e-a,text=b-a,resid=e-b,detail=e-d,visual=e-c,old=d-a,low_start=-a)
tr=[]; k8=[]
for x in events():
    u,i,k=x['u'],x['i'],x['k']; q=lookup.get(u)
    inputs=[x[n] for n in ('pre','caption','gray','old','real')]
    w=scores([t['wrap'] for t in inputs])
    row=dict(uid=u,rep=i,k=k,y=x['Y'],src=x['source'],behavior=x['word'],higher=x['meta']['higher'],**w)
    if x['panel']=='k8':
        assert k==2; q=read(D/'longitudinal_audit_20261210/rows'/next(a['filename'] for a in read(V/'manifest.json') if a['uid']==u));assert q['uid']==u
        k8.append(dict(**row,family=q['family'],prefix=q['prefix'],prior=x['prior']))
        continue
    e=refs[u,i,k];a=q['idx'][i,k-1]; b=q['idx'][i,k]
    assert k>=2 and e['Y']==x['Y']==a['Y']==b['Y'] and e['after']-e['before']==x['d']
    assert not e['drop'] and a['delivered'] and a['act']==x['word']
    assert a['wrap']==w['pre'] and a['insert']['wrap']==w['mid'] and abs(b['wrap']-w['post'])<1.e-6
    assert e['before'] in range(5) and e['after'] in range(5)
    row.update(family=q['sha'],before=e['before'],after=e['after'],rise=int(x['d']>0),any_after=int(e['after']>0),mc=int(bool(q['options'])))
    if q['options']:
        j=q['options'].index(q['gold'])
        v=scores([prob(a,j),prob(a['insert'],j),x['gray']['p'],x['old']['p'],prob(b,j)])
        assert abs(v['post']-x['real']['p'])<1.e-6
        row.update({'p_'+n:t for n,t in v.items()},win0=winner(a,j),winM=winner(a['insert'],j),win1=winner(b,j))
    tr.append(row)
train=pd.DataFrame(tr).sort_values(['family','rep','k'])
shared=pd.DataFrame(k8)
assert len(train)==431 and len(shared)==298 and shared.family.nunique()==83
assert shared.groupby('family')[['pre','prefix']].nunique().max().max()==1
assert not train.duplicated(['uid','rep','k']).any() and not shared.duplicated(['uid','rep']).any()
names=list(scores([0]*5))
mc=train.loc[train.mc==1].copy()
mc[names]=mc[['p_'+n for n in names]].to_numpy()
train.to_csv(O/'train.csv',index=False);shared.to_csv(O/'shared.csv',index=False)
def stat(r):
    print(r.shape[0],r.family.nunique(),r.src.value_counts().to_dict())
for subset in (mc,mc[mc.before==0],mc[mc.winM==0]):
    print("new density share",subset.groupby(pd.cut(subset.higher,[-1,0,0.99999999,1]),observed=True).rise.agg(['size','sum']))
    print("sign flip",sum(subset['round']*subset.resid<0),len(subset))
assert not shared.duplicated(['prefix','mid']).any()
print('shared mixed actions',len(shared[shared.groupby('family').y.transform('nunique')>1]))
stat(mc);stat(train);stat(shared)
print(pd.crosstab(mc.before,mc.after))
print(pd.crosstab(mc.win0,mc.winM))
print(mc.groupby(['win0','winM']).agg(n=('uid','size'),before=('before','sum'),after=('after','sum'),y=('y','sum')))
print('first pass',mc.groupby(['uid','rep']).ngroups)
# Weighted pair count matrix for each combination of positive and negative families.
N=5000
res=[];paired=[]
def calc(key,d,label,fields=names+['higher'],baseline='round',within=False,match=None):
    d=d.reset_index(drop=True)
    y=d[label].to_numpy(int)
    fi,idx=np.unique(d.family,return_inverse=True)
    n=len(fi)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    assert len(pos)*len(neg)>0 and len(pos)+len(neg)==len(d)
    pp=idx[pos,None]*n+idx[None,neg]
    def matrix(w=None):
        return np.bincount(pp.ravel(),weights=None if w is None else w.ravel(),minlength=n*n).reshape(n,n)
    keep=np.ones(pp.shape,bool) if match is None else (d[match].to_numpy()[pos,None]==d[match].to_numpy()[None,neg])
    denom=matrix(keep)
    mats=[]
    for name in fields:
        x=d[name].to_numpy(float)
        assert np.isfinite(x).all()
        m=matrix(keep*(1+np.sign(x[pos,None]-x[None,neg]))/2)
        strata=[np.arange(len(y))] if match is None else list(d.groupby(match).indices.values())
        check=sum(roc_auc_score(y[t],x[t])*int(y[t].sum())*int(len(t)-y[t].sum()) for t in strata if 0<y[t].sum()<len(t))
        assert abs(check-m.sum())<1e-8
        mats.append(m)
    # draw common families for all predictors and differences
    mats=np.stack(mats,-1)
    rng=np.random.default_rng(20261221)
    meta=dict(rows=len(y),pos=len(pos),neg=len(neg),families=n,groups=int(np.count_nonzero(denom.diagonal())),
              source_max=d.src.value_counts(normalize=True).max())
    def save(tag,point,boot,pairs,units):
        ok=np.isfinite(boot).all(axis=1);boot=boot[ok]
        ref=fields.index(baseline)
        for j,name in enumerate(fields):
            def ci(a):return tuple(np.quantile(a,[.025,.975]))
            lo,hi=ci(boot[:,j]);dl,dh=ci(boot[:,j]-boot[:,ref])
            res.append(dict(sample=key,target=label,method=tag,score=name,auc=point[j],lo=lo,hi=hi,
                ref=baseline,diff=point[j]-point[ref],diff_lo=dl,diff_hi=dh,pairs=int(pairs),units=units,
                valid_draws=len(boot),**meta))
        for first,second in [('post','mid'),('mid','pre'),('post','pre'),('resid','detail'),('resid','visual')]:
            if first not in fields or second not in fields:continue
            j=fields.index(first); l=fields.index(second);lo,hi=ci(boot[:,j]-boot[:,l])
            paired.append(dict(sample=key,target=label,method=tag,a=first,b=second,diff=point[j]-point[l],lo=lo,hi=hi))
    # Form AUROC from pooled event pairs after resampling whole families
    mult=rng.multinomial(n,np.ones(n)/n,size=N).astype(float)
    def agg(m):
        return np.sum((mult@m)*mult,axis=1)
    den=agg(denom)
    with np.errstate(invalid='ignore'):
        boot=np.stack([agg(m)/den for m in np.moveaxis(mats,-1,0)],axis=1)
    save('pooled' if match is None else 'matched_'+match,mats.sum(axis=(0,1))/denom.sum(),boot,denom.sum(),n)
    if within:
        j=np.flatnonzero(denom.diagonal())
        cells=mats[j,j]/denom[j,j,None]
        m=len(j)
        rng=np.random.default_rng(20261221)
        b=rng.multinomial(m,np.ones(m)/m,size=N)@cells/m
        save('same_prefix',cells.mean(axis=0),b,denom[j,j].sum(),m)
for key,d in [('MC',mc),('MC_zero',mc[mc.before==0]),('MC_wrong_pre',mc[mc.win0==0]),
              ('MC_wrong_mid',mc[mc.winM==0]),('MC_first_eligible',mc.drop_duplicates(['uid','rep'])),
              ('MC_ZwZ2',mc[mc.src=='ZwZ2']),('MC_MME',mc[mc.src=='MME']),('all_wrap',train),('VP_wrap',train[train.mc==0])]:
    for target in ['rise','y','any_after']:calc(key,d,target)
# Post hoc headroom and clarity checks
calc('MC_headroom',mc[mc.before<4],'rise',match='before')
calc('MC_headroom',mc[mc.before<4],'rise')
calc('shared',shared,'y',within=True)
calc('shared_drop',shared[shared.prior<0],'y',within=True)
r=pd.DataFrame(res)
r.to_csv(O/'caption_auc.csv',index=False)
pd.DataFrame(paired).to_csv(O/'caption_contrasts.csv',index=False)
print(r.pivot(index=['sample','target','method','rows','pos','units'],columns='score',values='auc')[names].round(4).to_string())
