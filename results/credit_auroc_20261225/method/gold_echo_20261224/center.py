from echo import *
from mass import methods
from compare import pairboot,stats
def ledger():
 out=[]
 for arm in ['immediate','delay']:
    d=read('../uncertainty_credit_20261224/'+arm+'_scores.csv.gz').query("kind=='G2'").copy()
    d['a']=d.g0;d['p']=d.g1;d['b']=d.g2;d['y']=1
    x=scores(d)
    for key in methods:
        c=x[key].groupby(x.step).transform('mean')
        r=.25*(1+x[key]-c)
        assert r.between(0,.5).all() and np.allclose(r.groupby(x.step).mean(),.25)
        prev=r/x.Lprev;post=(1-r)/x.Lpost
        assert np.allclose(prev*x.Lprev+post*x.Lpost,1)
        out.append(dict(arm=arm,score=key,n=len(r),steps=x.step.nunique(),mean=r.mean(),seq=np.average(r,weights=1/x.N),lo=r.min(),p05=r.quantile(.05),med=r.median(),p95=r.quantile(.95),hi=r.max(),moved=(r-.25).abs().sum()/2/len(r),prev_relative=(prev/x.A.where(x.A>0)).median()))
 pd.DataFrame(out).to_csv('matched_ledger.csv',index=False)
def matched(d):
 out=[]
 for (model,y),g in d[d.gate_pick].groupby(['mode','y']):
    for scope,t in [('old',g),('old_open',g[g.k<4])]:
        idx,n,w,total=pairboot(t)
        den=total(np.ones(len(t)));mean=lambda v:total(v)/den
        for goal in ['L','mis','positive','abs','wrong_amount']:
            vals={}
            for method in methods:
                s=t[method]
                def get(arm):
                    v=t[arm]
                    z={'L':v,'mis':v*t.sign<0,'positive':v>0,'abs':v.abs(),'wrong_amount':np.maximum(-v*t.sign,0)}[goal]
                    v=mean(z)
                    return v+mean(s*z)-mean(s)*v
                vals[method]=np.array([get(a) for a in ['force','free']])
            for name,z in vals.items():
                for base in ['one','amountG','u']:
                    out.append(dict(reader=model,y=y,n=len(t),scope=scope,score=name,base=base,metric=goal,raw_f=z[0,0],raw_r=z[1,0],**stats(*(z-vals[base]))))
 return pd.DataFrame(out)
if __name__=='__main__':
 ledger()
 d=read_l()
 old=d.assign(force=d.L,free=d.L,mode='previous')
 t=[old]
 if Path('endpoints.csv').exists():t.append(d.merge(read('endpoints.csv'),on='id',validate='1:m'))
 matched(pd.concat(t,ignore_index=True)).to_csv('matched.csv',index=False)
