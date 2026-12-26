"""Recompute one mixed group, verify logged coefficients, and test edge cases. Python standard library."""
import csv, math, json, struct, statistics as st
from pathlib import Path
root=Path(__file__).resolve().parent
eps=1e-6
def f32(x):return struct.unpack('f',struct.pack('f',x))[0]
def clip(z):return min(5.,max(-5.,z))
def credits(v):
    if not v:return []
    mu=math.fsum(v)/len(v)
    sigma=math.sqrt(math.fsum((x-mu)**2 for x in v)/len(v))
    den=max(math.hypot(sigma,mu)+eps,max(map(abs,v))/5)
    def zero(x):return 0 if abs(x)<=4*math.ulp(1.) else x
    return [(clip(zero(x-mu)/(sigma+eps)),clip(zero(x)/(sigma+eps)) if min(v)!=max(v) else 0.,zero(x)/den) for x in v]
def replay():
    rows=json.loads((root/'example.json').read_text())['rows']
    Y=[x['y'] for x in rows]
    assert len(Y)==8 and sum(Y)==4
    rr=[]
    for i,row in enumerate(rows,1):
        assert abs((row['y']-st.mean(Y))/(st.stdev(Y)+eps)-row['base'])<2e-6
        assert len(row['p'])==len(row['z'])+1==len(row['delta'])+1
        for t,(a,b) in enumerate(zip(row['p'],row['p'][1:]),1):
            rr.append(dict(i=i,t=t,Y=row['y'],before=a,after=b,s=b-a,base=row['base']))
    v=[r['s'] for r in rr]
    for r,u in zip(rr,credits(v)):
        a=rows[r['i']-1];j=r['t']-1
        assert abs(a['z'][j]-u[1])<1e-10
        assert f32(r['base']+u[1])==r['base']+a['delta'][j]
        for k,x in enumerate(u):
            r['u'+str(k)]=x
            r['A'+str(k)]=f32(r['base']+x)
    return rr
if __name__=='__main__':
    assert credits([])==[]
    assert credits([.2])[0][:2]==(0,0) and credits([.2])[0][2]>0
    assert credits([0,0])==[(0,0,0)]*2
    a=credits([.6,0,.6])
    assert a[1][0]<0 and a[1][1:]==(0,0)
    assert all(abs(a[0][j]-a[1][j]-a[2][j])<1e-8 for j in [1,2])
    assert all(s[1]==5 and 0<s[2]<2 for s in credits([.2,.21,.19,.2]))
    rows=replay()
    assert len(rows)==12
    with (root/'example.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Verified 8 trajectories, 12 turns, zero and constant pools, saturation and equal-net example.')
    v=[r['s'] for r in rows]
    print(st.mean(v),st.pstdev(v),math.hypot(st.mean(v),st.pstdev(v))+eps)
    for r in rows:print(r['i'],r['t'],r['Y'],*(round(r[k],4) for k in ('s','base','u0','u1','u2','A0','A1','A2')))
