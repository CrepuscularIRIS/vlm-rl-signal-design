"""Read-only analysis of saved formal trajectories. Outputs local tables only."""
from pathlib import Path
import pandas as pd,numpy as np,json,gzip,hashlib
from scipy.stats import chi2
from collections import Counter
O=Path(__file__).resolve().parent; M=O.parent; R=M.parent/'ideaspark_run/condition-continue-credit'
D=R/'pair_credit_log_20261224/raw'; S=R/'sg51_mentor_20261219/raw'
def save(rows,f):
    pd.DataFrame(rows).to_csv(O/(f+'.csv'),index=False,float_format='%.7f')
used={}
def digest(f):
    used[str(f.relative_to(M.parent))]=hashlib.sha256(f.read_bytes()).hexdigest()
    return used[str(f.relative_to(M.parent))]
def read(f):
    digest(f);return pd.read_csv(f,keep_default_na=False).set_index('uid',verify_integrity=True)
def load(f):
    digest(f);return json.loads(f.read_text())
z=read(M/'pair_bench_20261224/paired.csv.gz')
raw=read(next(D.glob('eval*delay*/paired_by_uid.csv'))).loc[z.index]
hy=read(M/'hybrid_k0_eval_20261220/vs_B51.csv').loc[z.index]
assert len(z)==8296 and z.family.nunique()==6466 and z.groupby('family').bench.nunique().max()==1
worker=next((M/'hybrid_k0_eval_20261220/raw').glob('eval*/worker.py'))
cf=[]
for p in [*S.glob('eval*/run_provenance.json'),*D.glob('eval*/run_provenance.json')]:
    cfg=load(p);v=cfg['configuration']
    assert cfg['runner_files']['worker.py']==digest(worker)
    cf.append(dict(run=p.parent.name,**{i:v[i] for i in ['samples','seed','temperature','top_p','budgets','max_rounds','cases_sha256']},worker=digest(worker)))
assert len(cf)==3 and len(set(tuple(str(a) for a in list(c.values())[1:]) for c in cf))==1
save(cf,'decode')
for a,name in zip('ABID',['A51','B51','ImmediateStep51','DelayStep51']):
    for s,key in zip(['','c','e','r','t'],['correct','crops','end','raw_end','gen_tokens']):
        v=raw[name+'_'+key]
        if a!='A':assert (v==z[a+s]).all()
        z[a+s]=v
for a in 'ABSK':
    for s,u in [('','y'),('c','n'),('e','end')]:
        if a in 'AB':assert z[a+s].eq(hy[a+u]).all()
        else:z[a+s]=hy[a+u]
arms='ABIDSK'
assert z[list(arms)].sum().to_list()==[4434,4506,4493,4478,4467,4470]
assert (z.bench==raw.benchmark).all()
z['chart']=z.cat.isin(['chart','Perception/Diagram and Table','Reasoning/Diagram and Table','Documents, Charts,& Tables'])
assert z.chart.sum()==535
z['w']=100/9/z.groupby('bench').B.transform('size')
rng=np.random.default_rng(20261224); N=5000
def boot(x,cols):
    t=x.assign(count=1).groupby('family')[cols+['count']].sum().to_numpy(float)
    v=np.empty((N,len(cols)))
    for i in range(0,N,125):
        d=t[rng.integers(len(t),size=(125,len(t)))].sum(1)
        v[i:i+125]=d[:,:-1]/d[:,[-1]]
    return v
def ci(x):return np.percentile(x,[2.5,97.5])
contr=['BA','IB','DB','DI','SB','KB','DA','IA']
tables=[];parts=[];surv=[];summary=[];diags=[];qby=[];est=[];draws=[];sizes=[]
for title,x in [('all',z),*z.groupby('bench'),('tables',z[z.chart]),('rest',z[~z.chart]),('o3chart',z[(z.bench=='o3bench')&z.chart]),('o3map',z[(z.bench=='o3bench')&~z.chart])]:
    for a in arms:
        y=x[a]; c=x[a+'c'];end=x[a+'e'];ok=end.eq('answer')
        row=dict(sample=title,arm=a,n=len(x),correct=sum(y),acc=y.mean()*100,crop=c.mean(),zero=sum(c==0),direct=sum((c==0)&ok),one=sum(c==1),middle=sum(c.between(2,5)),deep=sum(c>=6),last2=sum(c>=10),cap=sum(c==11),cap_ans=sum((c==11)&ok),bad=sum(~ok),deep_bad=sum((c>=6)&~ok),cap_correct=sum(y[c==11]),long_correct=sum(y[c>=6]),cap_limit=sum((c==11)&(end=='round_limit')))
        tables.append(row)
        for k in range(1,12):
            surv.append(dict(sample=title,arm=a,k=k,reach=sum(c>=k),share=(c>=k).mean(),conditional=sum(c>=k)/max(1,sum(c>=k-1))))
    for a,b in contr:
        ac,bc=x[a+'c'],x[b+'c'];dy=x[a]-x[b];t=ac-bc
        ca,cb=x[a+'e'].eq('answer'),x[b+'e'].eq('answer')
        splits={'count':np.select([t<0,t>0],['shorter','longer'],'same'),
            'budget':np.select([(ac<=5)&(bc<=5),(ac>5)&(bc<=5),(ac<=5)&(bc>5)],['both_le5','new_deep','old_deep'],'both_deep'),
            'full':np.select([ac.eq(11)&bc.eq(11),ac.eq(11),bc.eq(11)],['both11','new11','old11'],'neither'),
            'submit':np.select([ca&cb,ca,cb],['both_answer','new_only','old_only'],'neither'),
            'start':np.select([ac.eq(0)&bc.eq(0),ac.eq(0),bc.eq(0)],['both0','new0','old0'],'both_crop'),
            'total':np.repeat('all',len(x))}
        for kind,labs in splits.items():
            assert len(labs)==len(x)
            for k in np.unique(labs):
                j=labs==k; v=dy[j]
                parts.append(dict(sample=title,contrast=a+b,split=kind,group=k,n=sum(j),gain=sum(v==1),loss=sum(v==-1),net=sum(v),flip=sum(v!=0),flip_rate=(v!=0).mean(),dc=t[j].sum(),macro_contrib=(v*x.w[j]).sum()))
    if title not in z.bench.unique():continue
    cols=list(arms)+[a+'c' for a in arms]
    est.append(x[cols].mean().values);sizes.append(len(x));draws.append(boot(x,cols))
save(tables,'scores');save(parts,'partitions');save(surv,'survival')
est=np.stack(est);dr=np.stack(draws);bs=sorted(z.bench.unique())
for a,b in contr:
    for metric,fac in [('acc',100),('crops',1)]:
        l,r=[cols.index(i+('c' if fac==1 else '')) for i in (a,b)]
        d=(est[:,l]-est[:,r])*fac;s=(dr[:,:,l]-dr[:,:,r])*fac
        var=s.var(axis=1,ddof=1); mu=np.average(d,weights=1/var);Q=np.sum((d-mu)**2/var)
        for typ,wt in [('macro',None),('micro',sizes)]:
            point=np.average(d,weights=wt); lo,hi=ci(np.average(s,axis=0,weights=wt))
            summary.append(dict(contrast=a+b,metric=metric,avg=typ,diff=point,lo=lo,hi=hi))
        diags.append(dict(contrast=a+b,metric=metric,Q=Q,df=8,p=chi2.sf(Q,8),num_positive=sum(d>0),lo_above_zero=sum(np.quantile(s,.025,axis=1)>0),hi_below_zero=sum(np.quantile(s,.975,axis=1)<0)))
        for name,diff,v in zip(bs,d,s):
            lo,hi=ci(v);qby.append(dict(contrast=a+b,metric=metric,bench=name,diff=diff,lo=lo,hi=hi,contrib=diff/9))
save(summary,'effects');save(diags,'heterogeneity');save(qby,'bench_effects')
digest(M/'pair_bench_20261224/shift.csv');sh=pd.read_csv(M/'pair_bench_20261224/shift.csv')
for a,b in ['IB','DB','DI']:
    for name,xx in [('all',z),*z.groupby('bench')]:
        for sub,mask in [('both0',(xx[a+'c']==0)&(xx[b+'c']==0)),('to0',(xx[a+'c']==0)&(xx[b+'c']>0)),('both6+',(xx[a+'c']>=6)&(xx[b+'c']>=6))]:
            v=sh[(sh.bench==name)&(sh.cat=='all')&(sh['compare']==a+b)&(sh.subset==sub)]
            assert len(v)==1 and v.iloc[0].net==(xx[a]-xx[b])[mask].sum() and v.iloc[0].n==mask.sum(),(a,b,name,sub,len(v),v,mask.sum())
# Revisiting matched B51 budgets with family intervals
budget=read(R/'gold_anchor_b5_20261213/paired750.csv')
for key,t in [('correct','B'),('crops','Bc')]:assert z.loc[budget.index,t].eq(budget['B11_'+key]).all()
budget['family']=z.family; bl=[]
for name,x in budget.groupby('benchmark'):
    d=x.B11_correct-x.B5_correct
    lo,hi=ci(boot(x.assign(change=d),['change'])[:,0]*100)
    bl.append(dict(bench=name,n=len(x),diff_pp=d.mean()*100,lo=lo,hi=hi,gain=sum(d==1),loss=sum(d==-1),delta_c=(x.B11_crops-x.B5_crops).mean()))
save(bl,'budget')
# First-view coverage on external reference boxes. No label construction on generated behavior words.
refs=load(R/'three_questions_20261213/panel.json')
old=M/'hybrid_k0_eval_20261220/paths.json.gz';digest(old);hist=json.load(gzip.open(old))
def state(box,refs):
    def frac(t):
        return np.prod([max(0,min(box[j+2],t[j+2])-max(box[j],t[j]))/(t[j+2]-t[j]) for j in (0,1)])
    c=[frac(t) for t in refs]
    return 'miss' if max(c)==0 else 'covered' if min(c)>=.9 else 'partial'
rr=[]
for m in refs:
    u=m['uid'];row=z.loc[u];assert m['bench']==row.bench and row.B==m['Y']
    for a in 'ABID':
        boxes=hist[u]['A51']['b'] if a=='A' else json.loads(row[a+'boxes'])
        assert len(boxes)==row[a+'c']
        if a=='B' and boxes:assert boxes[0]==m['nat']
        pre=state(boxes[0],m['refs']) if boxes else 'no_crop'
        rr.append(dict(uid=u,bench=row.bench,family=row.family,arm=a,first=pre,more=int(len(boxes)>=2),ans=int(len(boxes)==1 and row[a+'e']=='answer'),y=row[a],hit2=int(len(boxes)>1 and state(boxes[1],m['refs'])!='miss')))
df=pd.DataFrame(rr);assert len(df)==941*4
states=[]
for keys,g in pd.concat([df,df.assign(bench='pooled')]).groupby(['bench','arm','first']):
    states.append(dict(bench=keys[0],arm=keys[1],state=keys[2],n=len(g),families=g.family.nunique(),more=sum(g.more),cont_rate=g.more.mean(),answer_after1=sum(g.ans),correct=sum(g.y),second_touch=sum(g.hit2)))
save(states,'states')
wide=df.pivot(index='uid',columns='arm',values='first')
matched=[]
for a,b in ['BA','IB','DB','DI']:
    for key in ['miss','partial','covered']:
        x=z.loc[wide[(wide[a]==key)&(wide[b]==key)].index]
        for sub,x in [('all',x),*x.groupby('bench')]:
            if not len(x):continue
            val=x[a+'c'].ge(2).astype(int)-x[b+'c'].ge(2).astype(int)
            lo,hi=ci(boot(x.assign(delta=val),['delta'])[:,0]*100)
            matched.append(dict(sample=sub,more_a=sum(x[a+'c']>=2),more_b=sum(x[b+'c']>=2),net_y=sum(x[a]-x[b]),contrast=a+b,state=key,n=len(x),families=x.family.nunique(),diff_pp=val.mean()*100,lo=lo,hi=hi))
save(matched,'same_coarse_state')
# Actual training drift and process eligibility
fset=dict(B=next((S/'formal_v1_grpo').glob('sc*/cost_rollouts.jsonl')),I=next((D/'formal_v1_grpo').glob('*immediate/cost_rollouts.jsonl')),D=next((D/'formal_v1_grpo').glob('*delay/cost_rollouts.jsonl')))
train=[];allsteps={}
for a,f in fset.items():
    digest(f)
    steps={}
    for x in map(json.loads,f.open()):
        k=(x['step'],x['qid'],x['i']); assert k not in steps
        steps[k]=(int(x['Y']),x['C'],x['policy_tokens'],x['raw_all'] if 'raw_all' in x else x['gate'],int(bool((x.get('fw') or {}).get('second_turns'))),x['terminal']=='answer',abs(x['delta']) * (not x['excluded']), x['excluded'],((x.get('fw') or {}).get('second_turns') or [0])[0],x['delta'],abs(x['stock'])*(not x['excluded']))
    assert len(steps)==103936
    tb=pd.DataFrame.from_dict(steps,orient='index',columns=['y','c','tok','b0','hit','norm','cost','excluded','later','signed','stock']);tb.index=pd.MultiIndex.from_tuples(tb.index,names=['step','qid','i'])
    if a!='B':assert tb.hit.sum()==(9703 if a=='I' else 8983)
    grp=tb.groupby(level=[0,1])
    assert grp.size().eq(8).all() and tb.b0.eq(grp.y.transform('min')).all()
    assert tb[tb.hit>0].tok.min()>0 or a=='B'
    assert (tb.loc[tb.cost>0,'tok']>0).all()
    m=tb.c.mask(tb.excluded).groupby(level=[0,1]).transform('mean')
    assert np.allclose(tb.cost,(.0353553*tb.b0*(m-tb.c).abs()).mask(tb.excluded,0),atol=1e-7)
    tb['pair']=tb.hit/tb.tok.clip(lower=1)
    tb['is_zero']=tb.c.eq(0)
    allsteps[a]=grp.agg(y=('y','sum'),c=('c','sum'),tok=('tok','sum'),b0=('b0','min'),hit=('hit','sum'),cost=('cost','sum'),zero=('is_zero','max'),pair=('pair','sum'))
    for step,g in tb.groupby(level=0):
        train.append(dict(arm=a,step=step,n=len(g),crop=g.c.mean(),acc=g.y.mean(),zero=sum(g.c==0),direct=sum(g.c.eq(0)&g.norm),maxed=sum(g.c==5),selected=g.hit.sum(),allcorrect=g.b0.sum(),tok=g.tok.mean(),cost_l1=g.cost.sum(),pair_l1=g.pair.sum(),stock_l1=g.stock.sum(),first_pair=sum(g.later==2),front1_l1=.25*g.pair[g.later==2].sum() if a=='D' else 0,cost_zero_plus=g.signed[g.c.eq(0)].sum(),active_b0=sum(g.cost>0)))
save(train,'training')
dif=[]
for a,b in ['DI','IB','DB']:
    x=allsteps[a];assert set(x.index)==set(allsteps[b].index)
    y=allsteps[b].loc[x.index];same=(x[['y','c','tok']]==y[['y','c','tok']]).all(axis=1)
    for step,g in same.groupby(level=0):
        i=x.loc[step];j=y.loc[step]
        dif.append(dict(contrast=a+b,step=step,n=len(g),same=sum(g),same_c=sum(i.c==j.c),same_y=sum(i.y==j.y),same_hits=sum(i.hit==j.hit),any_a=sum(i.hit>0),any_b=sum(j.hit>0),common_hit=sum((i.hit>0)&(j.hit>0)),common_b0=sum(i.b0*j.b0)))
save(dif,'train_overlap')
mass=[]
for a,b in ['DI','IB','DB']:
    x=allsteps[a]; y=allsteps[b].loc[x.index]
    for label,ix in {'shared':x.b0.eq(1)&y.b0.eq(1),'only_a':x.b0.eq(1)&y.b0.eq(0),'only_b':x.b0.eq(0)&y.b0.eq(1),'neither':x.b0.eq(0)&y.b0.eq(0)}.items():
        for key in ['all','any_zero','no_zero']:
            ids=ix if key=='all' else ix&((x.zero|y.zero)==(key=='any_zero'))
            r=x[ids];t=y[ids]
            mass.append(dict(contrast=a+b,eligible=label,stratum=key,n=len(r),cost_a=r.cost.sum(),cost_b=t.cost.sum(),delta=r.cost.sum()-t.cost.sum(),pair_a=r.pair.sum(),pair_b=t.pair.sum(),zero_a=sum(r.zero),zero_b=sum(t.zero)))
save(mass,'feedback')
for a in 'ID':
    assert abs(allsteps[a].pair.sum()-dict(I=17.906,D=17.068)[a])<.001
for kind in ['count','budget','full','submit','start','total']:
    q=pd.DataFrame(parts);q=q[(q.split==kind)&(q['sample']=='all')].groupby('contrast').sum(numeric_only=True)
    assert (q.n==len(z)).all()
    for a,b in contr:
        assert np.isclose(q.loc[a+b,'macro_contrib'],((z[a]-z[b])*z.w).sum())

(O/'sources.json').write_text(json.dumps(used,indent=2))
print('Verified 4 paired arms, 2 historical arms, 941 states, 750 paired budgets and 3 training ledgers.')
