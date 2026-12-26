from echo import *
from mass import methods
from itertools import combinations
def check():
 d=read_l();out=[]
 for tag in ['ia51','da51','ib51','db51']:
    x=read('../evidence_return_20261224/'+tag+'_slots.csv').query('mc==True').copy()
    assert len(x)==960 and x.fam.nunique()==120
    x['p']=x.P1;x['a']=x.P0;x['b']=x.raw_level.fillna(x.P1);x['y']=1
    x=scores(x)
    assert np.allclose(x.amountG,x.raw_positive.fillna(0))
    x['slice']=x.j//4
    # Lifetime of a reference: other half of the same family only.
    h=x.groupby(['fam','slice']).mean(numeric_only=True).reset_index()
    assert np.array_equal(h.slice,np.tile([0,1],120))
    h['L']=(h.R-h.C).values.reshape(-1,2)[:,::-1].ravel()
    h['change']=h.L!=0;h['big']=h.L.abs()>=.125;h['help']=h.L>0
    h['incl']=1.
    for target in ['change','big','help','direction']:
        z=h if target!='direction' else h[h.change]
        aa=auc(z,tag,target if target!='direction' else 'help',methods[:-1]+['Odds'],ref='amountG')
        for r in aa:r['goal']=target
        out+=aa
    dct={}
    for nm,q in [('all',h),('withgate',h[h.raw_gate>0])]:
        i,k,w=boot(q)
        for s in methods[:-1]:
            def count(v):return w@np.bincount(i,weights=v,minlength=k)
            fixed=ratio(count(q.L),count(np.ones(len(q))))
            v=ratio(count(q.L*q[s]),count(q[s]))
            m=v-fixed;lo,hi=ci(m)
            dct[nm,s]=[tag,nm,s,len(q),k,fixed[0],v[0],m[0],lo,hi]
    yield list(dct.values())
 pd.DataFrame(out).to_csv('bridge_auc.csv',index=False)
def extra():
 d=read_l();out=[]
 for y,q in d[d.gate_pick].groupby('y'):
    i,n,w=boot(q)
    rows=np.vstack([w,np.ones((n,n))-np.eye(n)])
    for metric,t in [('L',q.L),('mis',q.L*(2*y-1)<0),('big',q.L.abs()>=.125),('help',q.L>0)]:
        def total(x):return rows@np.bincount(i,weights=np.array(x,dtype=float),minlength=n)
        def avg(x):return ratio(total(x*t),total(x))
        for s in ['echoG','echoLog','echoOdds','u','amountOdds','amountG']:
            for ref in ['one','amountG','u','amountOdds']:
                a=avg(q[s]);b=avg(q[ref])
                v=a-b;l,r=ci(v[:-n])
                out.append(dict(y=y,metric=metric,method=s,ref=ref,delta=v[0],lo=l,hi=r,loo_min=v[-n:].min(),loo_max=v[-n:].max(),largest=q[s].max()/q[s].sum()))
 pd.DataFrame(out).to_csv('pair_weight.csv',index=False)
if __name__=='__main__':
 extra()
 t=pd.DataFrame([v for batch in check() for v in batch],columns=['tag','sub','score','n','fam','baseline','L','gap','lo','hi'])
 t.to_csv('bridge_mass.csv',index=False)
 print(t.query("score=='echoG'").round(4).to_string(index=False))
