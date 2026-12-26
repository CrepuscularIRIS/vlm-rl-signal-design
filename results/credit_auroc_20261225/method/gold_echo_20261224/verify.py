from echo import *
from regrade import verify as checks
from sklearn.metrics import roc_auc_score
import re
checks()
d=read_l()
z=read('endpoints.csv')
a=read('paired_auc.csv')
b=read('paired_picks.csv')
c=read('matched.csv')
o=read('outcomes.csv.gz')
assert len(o)==25600 and (o.groupby(['mode','id','arm','j']).size()==4).all()
for reader,t in z.groupby('mode'):
 q=d.merge(t,on='id',validate='1:1')
 assert len(q)==200
 for arm in ['force','free']:
    v=o[(o['mode']==reader)&(o.arm==arm)].groupby(['id','j']).y.mean().unstack().loc[q.id].values
    assert np.array_equal((v[:,:4]-v[:,4:]).mean(1),q[arm].values)
 for y,orig in q.groupby('y'):
    for scope,sub in [('old_open',orig[orig.gate_pick&(orig.k<4)]),('old',orig[orig.gate_pick]),('open',orig[orig.k<4])]:
        if scope=='old_open':assert len(sub)==(65 if y else 42)
        for arm,col in [('force','forced'),('free','free')]:
            bad=sub[arm]*(2*y-1)<0
            if scope=='old':
                for rule in ['gate','pos','s']:
                    cmp=orig[orig[rule+'_pick']]
                    sel=b[(b.reader==reader)&(b.y==y)&(b.arm==arm)&(b.score==rule)].iloc[0]
                    actual=(cmp[arm]*(2*y-1)<0).mean()
                    assert np.isclose(actual,sel.mis) and np.isclose(actual-bad.mean(),sel.d_mis)
            for key in ['u','amountG','echoG','Odds','echoOdds']:
                l=sub[bad];h=sub[~bad]
                v=l[key].values[:,None]-h[key].values[None,:]
                wt=1/(l.incl.values[:,None]*h.incl.values[None,:])
                wt[wt==16]=216*215/(54*53)
                m=np.average((v>0)+.5*(v==0),weights=wt)
                r=a[(a.reader==reader)&(a.y==y)&(a.scope==scope)&(a.target=='mis')&(a.score==key)&(a['match']=='all')].iloc[0]
                assert np.isclose(m,r[col]) and np.isclose(r.free-r.forced,r.delta)
                if scope!='open' and key!='Odds':
                    rho=.25*(1+sub[key]-sub[key].mean())
                    t1=c[(c.reader==reader)&(c.y==y)&(c.scope==scope)&(c.metric=='L')&(c.base=='one')&(c.score==key)].iloc[0]
                    assert np.isclose(rho.mean(),.25)
                    assert np.isclose(np.average(sub[arm],weights=rho)-sub[arm].mean(),t1[col])
 print(reader,'checked both endpoints, all 3 selections and 5 scores')
for name in ['paired_auc','sensitivity']:
 t=read(name+'.csv')
 assert t.forced.between(0,1).all() and t.free.between(0,1).all()
print('verified')
for f in Path().glob('*.zh.md'):
 for p in re.findall(r'\]\(([^)]+)\)',f.read_text()):
    if not p.startswith('http'):assert Path(p.split('#')[0]).exists(),p
print('links checked')
from itertools import product
from subprocess import run
run(['sha256sum','--quiet','-c','sources.sha256'],check=True)
h=read('historical.csv');assert (len(h),h.source.nunique(),h.score.nunique())==(11286,23,270)
v=read('deep_states.csv');assert v.id.nunique()==142 and v.fam.nunique()==33 and v.S2.notna().sum()==114
p=read('deep_auc.csv')
g=o[(o['mode']=='actor')&(o.arm=='free')&(o.j<4)&~o.stop].groupby('id').y.mean().reindex(v.id)
assert np.allclose(g,v.QC,equal_nan=True)
for name,delta in [('gain',v.gain),('placebo',v.S2-v.S),('instant',v.Q1-v.S)]:
 s=v[delta.notna()].copy();s['event']=delta.loc[s.index]>0
 t=p[(p.group==name)&(p['match']=='uid')]
 for key in ['p','u','cont','dp','odds','gate_pick']:
    z=[.5 if a==b else float(a>b) for _,x in s.groupby('uid') for a,b in product(x.loc[x.event,key],x.loc[~x.event,key])]
    row=t[t.score==key].iloc[0];assert len(z)==row.pairs and np.isclose(np.mean(z),row.auc)
k=read('continue_k8.csv');assert len(k)==456 and not k.duplicated(['uid','model']).any()
t=read('k8_auc.csv');u=k[(k.model=='B')&(k.mc==1)&(k.nC>0)]
assert len(u)==92 and sum(u.QC>u.S)==37
for key in ['G','U','H','horizon','commit','cont']:
    v=t.query('score==@key and tag=="B" and kind=="mc" and target=="gain" and match=="all"').iloc[0]
    assert np.isclose(roc_auc_score(u.QC>u.S,u[key]),v.auc)
assert read('natural51.csv').gain.max()==0
print('catalog, direct scoring and within-question AUROCs verified')
