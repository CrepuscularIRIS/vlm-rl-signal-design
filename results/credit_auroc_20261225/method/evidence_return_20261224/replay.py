"""Per-path timing and matched credit supply. No writing to the actor."""
from stats import *
from math import log,exp,log1p
from collections import Counter
C=E.parents[2]
def vals(p,lp,mc):
    out=[]
    for j in range(2,len(p)):
        v=score(p[j-2],p[j-1],p[j],mc)
        def phi(k):
            a=min(1-1e-12,max(1e-12,p[k]))
            return log(a)-log1p(-a) if mc else lp[k]
        v["odds"]=phi(j)-phi(j-1)
        out.append(v)
    return out
methods=['gate','positive','surplus','odds','soft']
def select(t):
    y=[]
    for keys,g in t.groupby(['step','mc'],sort=True):
        k=int(g.gate.sum())
        for m in methods:
            if (g[m]>0).sum()<k:print('not enough',m,keys)
            u=g[g[m]>0].sort_values([m,'rand'],ascending=[False,True]).head(k)
            for r in u.itertuples():
                j=int(getattr(r,m+'_j'))
                y.append(dict(step=r.step,mc=r.mc,rand=r.rand,method=m,j=j,same_traj=r.gate==1,same_request=r.gate_j==j and r.gate==1,length=r.length,seq=r.seq,amount=getattr(r,m),local_gain=r.p[j]-r.p[j-1],pre=r.p[j-1],post=r.p[j],record=r.p[j]>max(r.p[:j])))
    return pd.DataFrame(y)
def pathframe(d):
    rows=[]
    for path,g in d.groupby('path'):
        r=dict(path=path,fam=g.fam.iloc[0])
        g=g.sort_values('k')
        for m in methods:
            v=g.loc[g[m].idxmax()]
            r[m]=v[m];r[m+'_k']=v.k
            for label in ['end','later','late_only']:r[m+'_'+label]=int(v[label])
        rows.append(r)
    return pd.DataFrame(rows)
def pathcheck():
    d=pd.read_csv(O/'deep.csv').query('mc==1 and y==1')
    p=pathframe(d)
    p.to_csv(O/'path.csv',index=False)
    rng=np.random.default_rng(20261224)
    a=[];n=p.gate.sum()
    for subset,df in [('same_paths',p[p.gate>0]),('matched_count',p)]:
        for m in methods:
            z=df[df[m]>0].nlargest(n,m)
            for l in ['later','end','late_only']:
                hit=z[m+'_'+l].sum()
                f=p.fam.unique()
                w=rng.multinomial(len(f),[1/len(f)]*len(f),N)
                def agg(t,key):
                    gb=t.groupby('fam')[key]
                    return w@gb.sum().reindex(f,fill_value=0).values/(w@gb.size().reindex(f,fill_value=0).values)
                v=agg(z,m+'_'+l);u=agg(p[p.gate>0],'gate_'+l)
                lo,hi=np.nanquantile(v-u,[.025,.975])
                a.append(dict(mode=subset,signal=m,target=l,n=len(z),hits=hit,original_same=sum((z.gate>0)&(z.gate_k==z[m+'_k'])),same_traj=sum(z.gate>0),lo=lo,hi=hi))
    pd.DataFrame(a).to_csv(O/'path_counts.csv',index=False)
def check(tag):
    folder=C/'pair_credit_log_20261224/raw/formal_v1_grpo'
    f=next(folder.glob('*'+tag+'/cost_rollouts.jsonl'))
    d=[]
    for idx,x in enumerate(map(json.loads,f.open())):
        z=x.get('fw')
        if not z:continue
        p=z['gold'];mc=x['kind']=='G2'
        s=vals(p,z['log_gold'],mc)
        assert list(z['second_turns'])==[j for j,v in enumerate(s,2) if v['gate']]
        h=hashlib.sha256(f"20261224/{tag}/{idx}".encode()).hexdigest()[:16]
        row=dict(step=x['step'],mc=mc,rand=h,seq=1/x['policy_tokens'],length=x['C'],p=p)
        for m in methods:
            v=[r[m] for r in s];row[m]=max(v);row[m+'_j']=int(np.argmax(v))+2
        d.append(row)
    x=pd.DataFrame(d);a=select(x);print(tag,len(x),len(a))
    assert a.groupby('method').size().nunique()==1 and len(a)==len(methods)*dict(immediate=9703,delay=8983)[tag]
    o=[]
    for m,g in a.groupby('method'):
        o.append(dict(method=m,n=len(g),any_positive=sum(x[m]>0),overlap=g.same_traj.sum(),same=g.same_request.sum(),first=sum(g.j==2),avg_cost=g.length.mean(),mass=g.seq.sum(),record=g.record.sum(),small=sum((g.local_gain<.01)&g.mc),median_d=g.local_gain.median(),median_start=g.pre.median()))
    pd.DataFrame(o).to_csv(O/(tag+'_availability.csv'),index=False)
    a.to_csv(O/(tag+'_offline.csv.gz'),index=False)
if __name__=='__main__':
    pathcheck()
    for tag in ['immediate','delay']:check(tag)
