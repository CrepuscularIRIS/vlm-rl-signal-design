from nine_table import get,j
import numpy as np,pandas as pd
from estimate import draw,run,save
d=pd.read_csv('states.csv',float_precision='round_trip')
rows=[]
for i,c in enumerate(j('nine.json')):
 q=get('forks',i);g=q['rows']
 if not g:continue
 ep=get('episodes',i)['rows'][q['rep']]
 assert q['k']<=ep['n'] and q['k']<5
 assert [r['rep'] for r in g]==[0,1,2,3]*2 and len(q['ctrl'])==4
 assert all(a['turns'][0]['seed']==b['turns'][0]['seed'] for a,b in zip(g[:4],g[4:]))
 assert [r['kind'] for r in g]==['real']*4+['swap']*4
 for r in g:
    assert len(r['turns'])+q['k']<=6
    for l,t in enumerate(r['turns']):
        b=len(c['images'])
        assert t['keep']==list(range(b))+[b+q['k']+l-1]
 y=np.array([r['Y'] for r in g])
 crop=np.array([r['n']>q['k'] for r in g])
 clean=np.array([r['clean'] for r in g])
 l=y[:4]-y[4:]
 a,b=l[:2].mean(),l[2:].mean()
 rows.append(dict(i=i,rep=q['rep'],k=q['k'],L=l.mean(),la=a,lb=b,real=y[:4].sum(),ctrl=y[4:].sum(),overlap=np.mean([s[0] for s in q['ctrl']]),real_crop=crop[:4].sum(),ctrl_crop=crop[4:].sum(),real_ok=clean[:4].sum(),ctrl_ok=clean[4:].sum(),anyChange=int(bool((l!=0).any()))))
x=pd.DataFrame(rows).merge(d,on=['i','rep','k'],validate='1:1')
assert len(x)==len(rows)
x['sensitive']=x.L.ne(0).astype(int);x['plus']=x.L.gt(0).astype(int);x['harm']=x.L.lt(0).astype(int)
x['mis']=np.where(x.Y==1,x.harm,x.plus)
x['mis_on_mixed']=x.mis.where(x.mixed==1)
x['rising']=x.G.gt(x.pre)
x['pos_echo']=np.where(x.Y==1,-x.pos,x.pos)
x['sync']=np.where(x.Y==1,-x.dG,x.dG)
x['both']=((x.la!=0)&(x.lb!=0))
x['agree']=np.sign(x.la)==np.sign(x.lb)
x['advsign']=np.sign(x.Y-x.right/8.)
x['harm_fork']=x.mis.where(x.L!=0)
x['sign']=x.plus.where(x.L!=0)
x['gain']=x.real.gt(x.F).where(x.F.notna())
x['saved']=x.real.ge(1).where(x.F.eq(0))
x.to_csv('forks.csv',index=False)
print(x.groupby('bench').agg(n=('L','size'),real=('real','sum'),ctrl=('ctrl','sum'),real_ok=('real_ok','sum'),ctrl_ok=('ctrl_ok','sum'),sensitive=('sensitive','sum'),plus=('plus','sum'),harm=('harm','sum'),both=('both','sum')))
base=draw(x)
known='G lowG lg odds U stop commit actH actU margin negH pre preU dG dlg dodds dnegH js absG area k'.split()
after='s us abs_next nextLG nextOdds nextG nextJS net gate fixed donation pos positive_I positive_D signed_D'.split()
for name,g in [('free',x),('removed',x[x.k>=2]),('first',x[x.k==1]),('low_overlap',x[x.overlap<=.25]),('clean',x[x.real_ok+x.ctrl_ok==8]),('mc',x[x.mc==1]),('short',x[x.mc==0]),('mixed_ok',x[(x.Y==1)&(x.mixed==1)]),('mixed_fail',x[(x.Y==0)&(x.mixed==1)]),('all_crops',x[x.real_crop+x.ctrl_crop==8])]:
 for y in ['sensitive','plus','harm','sign','anyChange','mis_on_mixed','harm_fork','gain','saved']:
    if y=='harm_fork':g1=g[g.mixed==1]
    else:g1=g
    run(g1,y,known,name,base,['G','U','dG','stop'])
    if y not in ['gain','saved']:
        u=g1[g1.nextG.notna()]
        run(u,y,known+after,name+'_next',base,['U','pos','abs_next','s','positive_D','donation'],'','U')
save('fork_auc.csv')
