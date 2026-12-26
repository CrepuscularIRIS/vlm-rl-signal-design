"""Targeted paired comparison of two time-allocation rules on archived B16 windows."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from credit import allocate

root = Path(__file__).resolve().parent
location = root.parent/'gold_location_20261224'
sys.path.insert(0,str(location))
from stats_loc import auc
from frame import build

def read(path):
    return pd.read_csv(path, float_precision='round_trip')

def frames():
    a=build().query('y==1').copy()
    # panel.build's idxmax on an all-zero flag returns the first row. Require hit.
    a['fixed']=.25*(a['gate_pick'] & (a['hit']==1))
    a['positive']=.25*a['pos']
    for _,part in a.groupby('path'):
        x=part.sort_values('k')
        assert x.k.tolist()==list(range(1,int(x.depth.iloc[0])))
        g=[x.a.iloc[0],x.p.iloc[0]]+x.b.tolist()
        assert np.allclose(g[:-2],x.a) and np.allclose(g[1:-1],x.p)
        new=allocate(g,[1]*(len(g)-1),normalize=False)
        assert np.allclose(new.donated[1:],x.positive)
        hit=np.flatnonzero(x.gate)
        old=np.zeros(len(x))
        if len(hit):old[hit[0]]=.25
        assert np.array_equal(old,x.fixed)
        # Request-level credit mass, prior to token division.
        full_i=np.r_[0.,4*old]
        for k,v in dict(fixed_I=full_i,fixed_D=full_i+np.r_[old,0.]-np.r_[0.,old],
                        positive_I=new.immediate,positive_D=new.delayed).items():
            a.loc[x.index,k]=np.asarray(v[:-1])
    return a

rows=[]
def score(q,name,target,weighted=False):
    for cols in [['fixed','positive'],['fixed_I','fixed_D'],['positive_I','positive_D']]:
        for r in auc(q,name,target,cols,wt=weighted,ref=cols[0]):
            rows.append(r)

    # Contrast the two settled Delay scores under the same paired resamples.
    other=auc(q,name,target,['fixed_D','positive_D'],wt=weighted,ref='fixed_D')[-1]
    other['score']='positive_D_vs_fixed_D'
    rows.append(other)

a=frames()
f4=read(root/'f4_scores.csv').query('mc==1 and y==1 and nxt==nxt')
v=f4.merge(a,on=['uid','rep','y','k'],validate='1:1',suffixes=('','_reconstructed'))
assert len(v)==len(f4)==320 and (v.sha==v.fam).all()
assert np.allclose(v.pre,v.a) and np.allclose(v.post,v.p) and np.allclose(v.nxt,v.d)
assert v.late_only.eq((v.after<=v.before)&(v.nextF>v.prevF)&(v.nextF>v.before)).all()
assert np.allclose(v.inPositive,v.positive)
v['incl']=1.
for key in ['late_only','later']:
    score(v,'F4_success',key)
print('F4',len(v),v.fam.nunique(),int(v.late_only.sum()))
for col in ['fixed','positive']:
    sel=v[col]>0
    print(col,'selected, hit',sel.sum(),(sel&v.late_only).sum())
pd.DataFrame(rows).to_csv('pos_f4.csv',index=False)
if not Path('endpoints.csv').exists():sys.exit()
f=read(root/'frame.csv').query('y==1 and sample==1')
z=f.merge(a[['path','k','fixed','positive','fixed_I','fixed_D','positive_I','positive_D']],on=['path','k'],validate='1:1')
assert len(z)==len(f)==128 and f.hit_archive.eq(1).all()
for mode in ['actor','sft']:
    y=read(root/'endpoints.csv')
    w=z.merge(y[y['mode']==mode],on='id',validate='1:1').query('k<4').copy()
    assert len(w)==114
    for endpoint in ['force','free']:
        w['help']=w[endpoint]>0
        w['harm']=w[endpoint]<0
        for target in ['help','harm']:
            score(w,mode+'_'+endpoint,target,True)
d=pd.DataFrame(rows)
d.to_csv(root/'comparison_auc.csv',index=False)
print(d.query('score in ["fixed","positive","positive_D_vs_fixed_D"]')[['scope','target','score','n','pos','nfam','auc','lo','hi','diff','dlo','dhi']].round(3).to_string(index=False))
