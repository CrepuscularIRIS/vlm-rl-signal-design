"""Post hoc diagnostic. Uniform expectation over within-stratum permutations, including identity."""
from nine_table import *
s=pd.read_csv('states.csv',float_precision='round_trip')
d=s[(s.k==1)&(s.n>=2)].copy()
res=[]
for i,x in d.groupby('i'):
 for key,parts in [('two',[x]),('sameT',[t for _,t in x.groupby('n')]),('sameT_3plus',[t for n,t in x.groupby('n') if n>=3]),('exact2',[x[x.n==2]]),('sameT_clean',[t for n,t in x[x.clean].groupby('n')])]:
    counts=[]
    for v in parts:
        if v.Y.nunique()!=2:continue
        y=v.Y.values;p=v.positive_I.values;t=v.pos.values
        a=np.flatnonzero(y==1);b=np.flatnonzero(y==0)
        h,j=np.where(~np.eye(len(v),dtype=bool))
        win=lambda w:.5*(1+np.sign(w))
        for l in a:
            for r in b:
                f=lambda col:win(col[l]-col[r])
                now=f(p);future=f(t);delay=f(p+.25*t)
                # Avoid roundoff tie-breaking by forming both complete sums first.
                perm=win((p[l]+.25*t[h])-(p[r]+.25*t[j])).mean()
                raw=f(v.dG.values);raw_next=f(v.nextG.values)
                assert abs(delay-f(v.positive_D.values))<1e-12
                counts.append([now,delay,perm,future,raw,raw_next])
    if not counts:continue
    vals=np.mean(counts,axis=0)
    res.append(dict(bench=x.bench.iloc[0],i=i,fam=x.fam.iloc[0],arm=key,n=len(counts),**dict(zip(['immediate','delay','perm','future','raw_now','raw_next'],vals))))
a=pd.DataFrame(res);a.to_csv('timing_groups.csv',index=False)
for key,x in a[a.arm.isin(['two','sameT'])].groupby('arm'):
 ref=pd.read_csv('g8_groups.csv')
 q=x.merge(ref[ref.arm==key],on='i',validate='1:1')
 assert len(x)==len(q) and np.allclose(q.positive_I,q.immediate) and np.allclose(q.positive_D,q.delay) and np.array_equal(q.n_x,q.n_y)
rg=np.random.default_rng(20261225);out=[]
cols=['immediate','delay','perm','future','raw_now','raw_next']
def emit(key,b,x,v,w):
 def stat(k,d,bs):
    lo,hi=np.quantile(bs,[.025,.975])
    return {k:d,k+'_lo':lo,k+'_hi':hi}
 r=dict(arm=key,bench=b,benches=x.bench.nunique(),q=len(x),fam=x.fam.nunique(),pairs=x.n.sum())
 for j,k in enumerate(cols):r.update(stat(k,v[j],w[:,j]))
 for h,j in [(1,0),(1,2),(1,3),(2,0),(3,0),(5,4)]:
    r.update(stat(cols[h]+'_minus_'+cols[j],v[h]-v[j],w[:,h]-w[:,j]))
 out.append(r)
for arm,x in a.groupby('arm'):
 vs=[];ws=[]
 for b,y in x.groupby('bench'):
    m=y.groupby('fam')[cols].mean().values
    n=len(m);v=m.mean(0);w=rg.multinomial(n,np.ones(n)/n,5000)@m/n
    vs.append(v);ws.append(w);emit(arm,b,y,v,w)
 emit(arm,'MACRO',x,np.mean(vs,0),np.mean(ws,0))
d=pd.DataFrame(out);d.to_csv('timing_control.csv',index=False)
print(d.query("bench=='MACRO'")[['arm','benches','q','pairs','immediate','delay','perm','future','delay_minus_perm','delay_minus_perm_lo','delay_minus_perm_hi','delay_minus_future','delay_minus_future_lo','delay_minus_future_hi']].round(3).to_string(index=False))
