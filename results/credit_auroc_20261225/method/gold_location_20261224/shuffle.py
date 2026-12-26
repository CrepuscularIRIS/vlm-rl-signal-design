from stats_loc import *
from itertools import combinations
d=add(pd.read_csv('labels.csv',float_precision='round_trip'))
a=pd.read_csv('action_grades.csv').pivot(index='id',columns='j',values='y').loc[d.id].values
j=np.array(list(combinations(range(8),4)))
f=2*(a[:,j].mean(2)-a.mean(1)[:,None])
assert np.array_equal(f[:,0],d.L.values)
np.testing.assert_allclose((f!=0).mean(1),pd.read_csv('control.csv').shuffle_change)
rng=np.random.default_rng(20261224)
out=[]
for y in [1,0]:
 x=d[d.y==y];v=f[x.index]
 print(y,'by slot',a[x.index].mean(0))
 choose=rng.integers(0,70,size=(5000,len(x)));choose[0]=0
 label=v[np.arange(len(x)),choose]
 wt=1./x.incl.values
 pair=wt[:,None]*wt[None,:];pair[pair==16]=216*215/(54*53)
 for target,lab in [('change',label!=0),('mis',label*(2*y-1)<0),('big',abs(label)>=.125)]:
    p=lab.astype(float);n=1-p
    den=((p@pair)*n).sum(1)
    for score in ['s','u','pos','b','abs','odds','loss','recover','gate_pick']:
        z=x[score].to_numpy(dtype=float)
        g=z[:,None]-z[None,:];win=(g>0)+.5*(g==0)
        roc=ratio(((p@(pair*win))*n).sum(1),den)
        r=roc[1:]
        out.append(dict(y=y,target=target,score=score,auc=roc[0],null=np.nanmean(r),q025=np.nanquantile(r,.025),q975=np.nanquantile(r,.975),ge=(np.sum(r>=roc[0])+1)/(np.isfinite(r).sum()+1)))
u=pd.DataFrame(out)
print(u.query('score in ["s","b","recover","abs","loss"] and target!="big"').round(3).to_string(index=False))
u.to_csv('shuffle.csv',index=False)
