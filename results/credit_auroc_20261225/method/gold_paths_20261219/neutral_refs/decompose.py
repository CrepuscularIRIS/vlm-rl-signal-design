"""Local descriptive readout. No model calls or policy optimization."""
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
s = pd.read_csv(D.parent/'three_arm_steps.csv',float_precision='round_trip')
orig = pd.read_csv(D.parent/'three_arm.csv',float_precision='round_trip')
assert len(s)==548 and len(orig)==96 and orig.family.nunique()==32
assert not s.duplicated(['arm','uid','k']).any()
rows=[]
for (arm,uid),g in s.groupby(['arm','uid']):
    g=g.sort_values('k')
    t=orig[(orig.arm==arm)&(orig.uid==uid)].iloc[0]
    assert g.k.tolist()==list(range(int(t['T'])+1))
    n=g.neutral.to_numpy(); r=g.raw.to_numpy()
    assert np.isclose(n[0],r[0]) and np.isclose(n[-1],t.mlast) and np.isclose(r[-1],t.rlast)
    assert np.allclose(g.gap,n-r)
    for i in range(1,len(n)):
        p=max(n[:i]); prev=n[i-1]; inc=n[i]-prev; old=p-prev
        draw=max(0.,p-n[i]); fresh=max(0.,n[i]-p)
        repair=min(max(0.,inc),old)
        assert np.isclose(inc,fresh+old-draw)
        assert np.isclose(max(0.,inc),fresh+repair)
        delta_r=r[i]-r[i-1]
        delta_d=(n[i]-r[i])-(prev-r[i-1])
        assert np.isclose(inc-delta_r,delta_d)
        rows.append(dict(arm=arm,uid=uid,family=t.family,k=i,T=len(n)-1,G0=n[0],G=r[i],
                         M=n[i],previous_M=prev,prior_peak=p,prior_peak_k=int(np.argmax(n[:i])),
                         S=inc,A=n[i]-n[0],B=n[i]-p,drawdown=draw,recovered=repair,new_high=fresh,
                         D=n[i]-r[i],delta_D=delta_d,raw_change=delta_r,
                         pair_change=n[i+1]-prev if i+1<len(n) else np.nan))
x=pd.DataFrame(rows)
assert len(x)==452 and x.B.le(x.A+1.e-12).all() and x.B.le(x.S+1.e-12).all()
x.to_csv(D/'turns.csv',index=False)
out=[]
for tau in [0.,.05,.1,.2]:
    for name,q in [('all',x),('after_first',x[x.k>1])]:
        a=q[q.S>tau]
        counts=dict(below_or_at_start=sum(a.A<=0),
                    above_start_not_peak=sum((a.A>0)&(a.B<=0)),
                    exceeds_peak=sum(a.B>0))
        assert sum(counts.values())==len(a)
        out.append(dict(scope=name,change_above=tau,turns=len(q),rising=len(a),**counts,
                        both_repair_and_new=sum((a.recovered>0)&(a.new_high>0)),
                        raw_down_neutral_up=sum(a.raw_change < -tau),
                        neutral_up_raw_up=sum(a.raw_change>tau)))
tab=pd.DataFrame(out)
tab.to_csv(D/'counts.csv',index=False)
print(tab.to_string(index=False))
for arm,uid,k in [('B51','o3bench:95',4),('B51','treebench:115',3),('SG51','o3bench:145',2),('SG51','treebench:138',2)]:
    w=x[(x.uid==uid)&(x.arm==arm)&(x.k==k)]
    print(w.drop(columns=['family','pair_change']).round(5).to_string(index=False))
