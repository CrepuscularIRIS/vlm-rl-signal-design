from panel import *
from sklearn.metrics import roc_auc_score
N=5000
def boot(x):
    idx,un=pd.factorize(x.fam);n=len(un)
    w=np.random.default_rng(20261224).multinomial(n,[1/n]*n,N).astype(float)
    return idx,n,np.vstack([np.ones(n),w])
def ci(x):return np.nanquantile(x[1:],[.025,.975])
def ratio(a,b):return np.divide(a,b,out=np.full(len(a),np.nan),where=b!=0)
def auc(x,scope,target,ms,match='all',wt=True,ref='pos'):
    y=x[target].to_numpy(bool);p,n=np.where(y)[0],np.where(~y)[0]
    a,b=np.repeat(p,len(n)),np.tile(n,len(p))
    if match!='all':
        m=x[match].values;keep=m[a]==m[b];a,b=a[keep],b[keep]
    if not len(a):return []
    i,k,w=boot(x);key=i[a]*k+i[b]
    inc=x.incl.to_numpy() if wt else np.ones(len(x))
    pair=1/(inc[a]*inc[b]);pair[pair==16]=252*251/(63*62)
    def calc(z):
        mat=np.bincount(key,weights=pair*z,minlength=k*k).reshape(k,k)
        if match in ['path','fam']:return w@np.diag(mat)
        return ((w@mat)*w).sum(1)
    den=calc(1.);out={};ties={}
    for m in ms:
        v=x[m].to_numpy(float);g=v[a]-v[b];out[m]=ratio(calc((g>0)+.5*(g==0)),den)
        ties[m]=pair[g==0].sum()/pair.sum()
        if match=='all' and np.all(inc==1):assert np.isclose(out[m][0],roc_auc_score(y,v))
    res=[]
    for m,val in out.items():
        lo,hi=ci(val);diff=val-out[ref];l,h=ci(diff)
        res.append(dict(scope=scope,target=target,match=match,score=m,n=len(y),pos=sum(y),pairs=len(a),nfam=len(set(i[a])|set(i[b])),posfam=len(set(i[a])),negfam=len(set(i[b])),auc=val[0],lo=lo,hi=hi,ref=ref,diff=diff[0],dlo=l,dhi=h,ties=ties[m],valid=np.isfinite(val[1:]).sum()))
    return res
ms=['gate','gate_pick','pos','pos_pick','s','s_pick','u','abs','d','odds','front','p','net','b','room','bound','us','fall','fraction','recover','err','k','loggain','brier','rescue','loss','opposite','collapse']
def add(x):
    x=x.copy()
    x['fraction']=x.pos/(1-x.p)
    x['loggain']=np.log(x.b)-np.log(x.p)
    x['brier']=(1-x.p)**2-(1-x.b)**2
    x['rescue']=x.pos*(1-x.p)
    x['loss']=(-x.front).clip(lower=0)
    x['opposite']=(1-2*x.y)*x.d
    x['collapse']=x['front'].abs()
    x['recover']=np.minimum((-x.front).clip(lower=0),x.pos)
    x['err']=(1-2*x.y)*x.front
    x['pbin']=np.minimum(9,np.floor(x.p*10))
    return x
def outcomes(x,L):
    z=x.copy();z['change']=L!=0;z['help']=L>0;z['harm']=L<0;z['mis']=(2*z.y-1)*L<0;z['agree']=(2*z.y-1)*L>0
    z['gain']=z.J>0;z['joint']=(L>0)&(z.J>0);z['magnitude']=np.abs(L)
    return z
def selected(x,label):
    rows=[];moves=[]
    for y,q in x.groupby('y'):
        q=outcomes(q,q[label])
        groups={m:q[q[m+'_pick']].sort_values('path') for m in ['gate','pos','s']}
        base=groups['gate'];idx,n,w=boot(base)
        assert len(base)==base.path.nunique()==(70 if y else 44)
        def est(g,metric):
            a=g[metric].to_numpy(float) if metric!='conditional' else g.mis.to_numpy(float)
            b=np.ones(len(g)) if metric!='conditional' else g.change.to_numpy(float)
            return ratio(w@np.bincount(idx,weights=a,minlength=n),w@np.bincount(idx,weights=b,minlength=n))
        for m,g in groups.items():
            assert g.path.to_list()==base.path.to_list()
            r=g.mis.to_numpy();sign=(2*y-1)*g[label].to_numpy()
            for baseline in ['gate','pos']:
                c=groups[baseline];diff=g.id.values!=c.id.values
                before=c.mis.to_numpy()
                moves.append(dict(label=label,y=y,rule=m,baseline=baseline,n=len(g),nfam=n,changed=diff.sum(),changed_fam=g[diff].fam.nunique(),mis=int(sum(r)),ties=sum(sign==0),correct=sum(sign>0),fix=sum(before&~r),hurt=sum(r&~before),fix_to_agree=sum(before&(sign>0)),fix_to_tie=sum(before&(sign==0)),same=sum((g.id.values==c.id.values)),k=g.k.mean()))
                for metric in ['mis','conditional','change','harm','help','agree',label,'magnitude','J','joint','p','u','pos','k']:
                    v=est(g,metric);d=v-est(c,metric);lo,hi=ci(v);a,b=ci(d)
                    rows.append(dict(label=label,y=y,rule=m,baseline=baseline,metric=metric,value=v[0],lo=lo,hi=hi,diff=d[0],dlo=a,dhi=b))
    return rows,moves
def main():
    d=add(pd.read_csv('labels.csv',float_precision='round_trip'))
    z=outcomes(d,d.L)
    u=[];v=[]
    for l in ['L','Lbad','pa','pb','ra','rb','ha','hb']:
        a,b=selected(d,l);u+=a;v+=b
    pd.DataFrame(u).to_csv('selection.csv',index=False);pd.DataFrame(v).to_csv('moves.csv',index=False)
    out=[]
    for key,x in [('success',z[z.y==1]),('failure',z[z.y==0]),('pooled',z)]:
        for goal in ['mis','change','help','harm','gain','joint']:
            out+=auc(x,key,goal,ms)
            out+=auc(x,key+'_raw',goal,ms,wt=False)
        out+=auc(x[x.change],key+'_direction','mis',ms)
        for m in ['path','fam','pbin','source','k']:
            for goal in ['mis','change']:
                out+=auc(x,key,goal,ms,m)
            out+=auc(x[x.change],key+'_direction','mis',ms,m)
        for m in ['s','gate','pos']:
            q=x[x[m+'_pick']]
            for goal in ['mis','change']:out+=auc(q,key+'_at_'+m,goal,ms)
        for nm,cond in [('allcrop',x.allcrop),('zwz2',x.source=='ZwZ2'),('mme',x.source=='MME'),('strong',x.L.abs()>=.125),('depth',x.k>=2),('nontiny',x.pos>.06209738914294238)]:
            out+=auc(x[cond],key+'_'+nm,'mis',ms)
        for label in ['pa','pb','ra','rb','ha','hb','Lbad']:
            q=outcomes(x,x[label]);out+=auc(q,key+'_'+label,'mis',ms)
    pd.DataFrame(out).to_csv('auroc.csv',index=False)
    split=[]
    for p,q in [('pa','pb'),('ra','rb'),('ha','hb')]:
        for key,x in [('all',d),('nonzero',d[(d[p]!=0)&(d[q]!=0)]),('signal',d[d.L!=0])]:
            split.append(dict(a=p,b=q,scope=key,n=len(x),same=(np.sign(x[p])==np.sign(x[q])).sum(),reverse=(x[p]*x[q]<0).sum(),corr=x[p].corr(x[q]),tied_a=(x[p]==0).sum(),tied_b=(x[q]==0).sum()))
    pd.DataFrame(split).to_csv('reliability.csv',index=False)
if __name__=='__main__':main()
