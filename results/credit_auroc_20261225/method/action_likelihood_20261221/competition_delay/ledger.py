"""Replay the first archived action-only batch. No writes to any training directory."""
from pathlib import Path
import sys,math,json,hashlib,struct,collections
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]/'locate_share_20261219/gold_delay_write_20261221'))
from reference import uncentered,redistribute
L=H.parents[2]/'ideaspark_run/condition-continue-credit/action_gold_b0_20261221_v1/receipts/live/cost_rollouts.jsonl'
data=L.read_bytes()
print('ledger',L,'sha256',hashlib.sha256(data).hexdigest())
groups=collections.defaultdict(list)
for line in data.splitlines():
    r=json.loads(line)
    assert r['step']==1
    groups[r['uid']].append(r)
assert len(groups)==256
def signed(z,n):
    # transfer in units of the total signed coefficient of the masked tokens
    return [0.]+[.25*min(n[t-1],n[t])*z[t] for t in range(1,len(z))]
def apply(z,n,d):
    return [v+(b-a)/k for v,a,b,k in zip(z,d,d[1:]+[0.],n,strict=True)]
def f32(x):
    return struct.unpack('f',struct.pack('f',x))[0]
rows=[];max_error=0
for g in groups.values():
    g.sort(key=lambda r:r['i'])
    assert len(g)==8 and len(set((r['qid'],r['kind']) for r in g))==1
    kind=g[0]['kind'];wins=sum(r['Y'] for r in g)
    seq=[r for r in g if r.get('fw')]
    for r in seq:
        f=r['fw'];q=f['gold']
        assert r['fw_status']=='ready' and len(q)==r['C']+1 and all(0<x<1 for x in q)
        a=[math.log(x)-math.log1p(-x) for x in q] if kind=='G2' else f['log_gold']
        r['competition']=[v-u for u,v in zip(a,a[1:])]
    ref=uncentered([x for r in seq for x in r['fw']['progress']])
    assert ref==[x for r in seq for x in r['fw']['z']]
    alt=uncentered([x for r in seq for x in r['competition']])
    pos=0
    for r in seq:
        f=r['fw'];n=[a+b for a,b in zip(f['box_tokens'],f['source_tokens'],strict=True)]
        T=r['C'];z=f['z'];c=alt[pos:pos+T];pos+=T
        assert len(n)==T and min(n)>0
        assert all(f32(f['base']+x)-f['base']==v for x,v in zip(z,f['actual_delta'],strict=True))
        if kind=='G4':assert c==z
        scores={}
        for name,h in [('orig',z),('new',c)]:
            scores[name]=h
            scores[name+'_send']=apply(h,n,signed(h,n))
            scores[name+'_gate'],d=redistribute(f['gold'],h,n,kind)
            for v in [scores[name+'_send'],scores[name+'_gate']]:
                err=abs(np.dot(n,v)-np.dot(n,h))
                max_error=max(max_error,err)
                assert err<1e-10
                if T==1: assert v==h
        for j in range(T):
            rows.append(dict(qid=r['qid'],i=r['i'],kind=kind,wins=wins,y=r['Y'],t=j+1,T=T,n=n[j],
                pre=f['gold'][j],post=f['gold'][j+1],base=f['base'],**{k:v[j] for k,v in scores.items()}))
    assert pos==len(alt)
df=pd.DataFrame(rows)
assert len(df)==6746
df.to_csv(H/'turns.csv',index=False)
print('max token-mass residual',max_error)
out=[]
for kind,d in df.groupby('kind'):
    print(kind,len(d),d.qid.nunique(),'paths',len(d[d.t==1]))
    for a,b in [('orig','new'),('orig','orig_send'),('new','new_send'),('orig','orig_gate'),('new','new_gate'),('orig','new_send')]:
        for scope,x in [('all',d),('mixed_fail',d[(d.wins>0)&(d.y==0)]),('mixed_success',d[(d.wins<8)&(d.y==1)]),
                        ('low_rise',d[(d.post<=.05)&(d.pre<d.post)]),('high_rise',d[(d.pre>=.95)&(d.pre<d.post)]),
                        ('single',d[d['T']==1]),('last',d[d.t==d['T']]),('first',d[d.t==1])]:
            if not len(x):continue
            u=x[a];v=x[b]
            p=(x.base+u).astype('float32');q=(x.base+v).astype('float32')
            out.append(dict(kind=kind,scope=scope,a=a,b=b,N=len(x),changed=int((abs(u-v)>1e-7).sum()),
               sign_cross=int((u*v<0).sum()),total_cross=int((p*q<0).sum()),ge1_a=int((u>=1).sum()),ge1_b=int((v>=1).sum()),
               gt5=int((v.abs()>5).sum()),mad=abs(u-v).mean(),weight_ratio=abs(x.n*v).sum()/abs(x.n*u).sum() if abs(x.n*u).sum() else None))
res=pd.DataFrame(out)
res.to_csv(H/'ledger_summary.csv',index=False)
print(res.query("scope=='all' or (kind=='G2' and a=='orig' and b=='new' and scope in ['low_rise','high_rise','mixed_fail','mixed_success'])").round(4).to_string(index=False))
