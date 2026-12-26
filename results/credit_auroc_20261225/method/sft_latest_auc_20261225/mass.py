from echo import *
methods=['one','u','amountG','amountLog','amountOdds','echoG','echoLog','echoOdds','b']
def ledger():
 out=[]
 for arm in ['immediate','delay']:
    d=read('../uncertainty_credit_20261224/'+arm+'_scores.csv.gz').query("kind=='G2'").copy()
    d['a']=d.g0;d['p']=d.g1;d['b']=d.g2;d['y']=1
    x=scores(d)
    assert np.allclose(x.u/4,x.rho) and (x.A>=0).all()
    for key in methods:
        r=x[key]/4
        prev=r/x.Lprev;post=(1-r)/x.Lpost
        assert r.between(0,.25).all() and np.allclose(prev*x.Lprev+post*x.Lpost,1)
        c=r.mean()
        out.append(dict(arm=arm,score=key,n=len(r),mean=c,median=r.median(),avg_seq=np.average(r,weights=1/x.N),low=(r<.05).mean(),zero_stock=sum(x.A==0),prev_relative=(prev/x.A.where(x.A>0)).median(),post_relative=(post/x.A.where(x.A>0)).median(),shift=(r-c).abs().sum()/2/len(r),same_token_shift=np.abs((r-c)/x.N).sum()/2))
 pd.DataFrame(out).to_csv('ledger.csv',index=False)
def summarize(x,title,label,y):
 i,n,w=boot(x)
 def base(v):return w@np.bincount(i,weights=np.asarray(v,float),minlength=n)
 a=x[label];bad=(a*(2*y-1)<0)
 def weight(mass,v):
    return ratio(base(mass*v),base(mass))
 out=[]
 wt=1/x.incl
 for score in methods:
    z=wt*x[score]
    for metric,t in [('L',a),('mis',bad),('wrong_Y',-np.minimum((2*y-1)*a,0)),('help',a>0),('abs',a.abs()),('dec_mis',bad)]:
        h=(a!=0) if metric=='dec_mis' else 1.
        val=weight(z*h,t);fixed=weight(wt*h,t)
        diff=val-fixed;lo,hi=ci(val);l,r=ci(diff)
        out.append(dict(panel=title,y=y,label=label,n=len(x),fam=n,score=score,metric=metric,value=val[0],lo=lo,hi=hi,delta=diff[0],dlo=l,dhi=r,avg_share=np.average(x[score]/4,weights=wt),eff=(z.sum()**2)/(z**2).sum(),fixed=fixed[0]))
 return out
def main():
 ledger();d=read_l();out=[]
 f=read_f();f['F']=f.immediate/4;f['nextFdiff']=f.future/4
 for y in [1,0]:
    x=d[d.y==y]
    for sub,q in [('old',x[x.gate_pick]),('all',x),('old_zwz',x[x.gate_pick&(x.source=='ZwZ2')])]:
        for lab in ['L','ha','hb','pa','pb','ra','rb','relaxed']:
            out+=summarize(q,sub,lab,y)
    for sub,q in [('f4',f[f.y==y]),('f4hit',f[(f.y==y)&f.gate])]:
        for lab in ['F','nextFdiff']:
            out+=summarize(q,sub,lab,y)
 pd.DataFrame(out).to_csv('mass.csv',index=False)
if __name__=='__main__':main()
