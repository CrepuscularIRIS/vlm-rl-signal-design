from stats_loc import *
def main():
    y=pd.read_csv('../delay_credit_auc_20261222/f4_scores.csv',float_precision='round_trip').query('mc==1').copy().sort_values(['uid','rep','k'])
    y['b']=y.groupby(['uid','rep']).post.shift(-1)
    y=y[y.b.notna()].copy()
    assert len(y)==541
    y['fam']=y.sha;y['source']=y.bench;y['path']=y.uid+'_'+y.rep.astype(str)
    y['p']=y.post;y['a']=y.pre;y['d']=y.b-y.p
    y['abs']=y.d.abs();y['pos']=y.d.clip(lower=0);y['u']=4*y.p*(1-y.p);y['s']=y.u*y.pos
    y['odds']=np.log(y.b/(1-y.b))-np.log(y.p/(1-y.p));y['front']=y.p-y.a
    y['bound']=y.u*(1-y.p);y['net']=y.b-y.a;y['us']=y.u*y['abs'];y['incl']=1.;y['lateharm']=y.nextF<y.prevF
    assert (y.later==(y.nextF>y.prevF)).all()
    out=[]
    for k,x in [('success',y[y.y==1]),('failure',y[y.y==0])]:
        for target in ['later','end','late_only','lateharm']:
            for m in ['all','path']:
                out+=auc(x,k,target,['gate','u','d','pos','s','odds','abs','bound','front','net','us'],m,False)
    pd.DataFrame(out).to_csv('f4.csv',index=False)
def old():
    out=[]
    for t in ['a51','b51','ia51','ib51','da51','db51']:
        v=pd.read_csv('../evidence_return_20261224/'+t+'_slots.csv',float_precision='round_trip').query('mc==True').fillna(0)
        v['half']=v.j//4
        v['p']=v.P1;v['u']=4*v.p*(1-v.p);v['pos']=v.raw_positive;v['s']=v.u*v.pos;v['gate']=v.raw_gate;v['bound']=v.u*(1-v.p);v['abs']=v.raw_signed.abs()
        h=v.groupby(['fam','half']).mean(numeric_only=True).reset_index()
        assert len(h)==240
        h['L']=(h.R-h.C).values.reshape(-1,2)[:,::-1].flatten()
        h['incl']=1.;h['change']=h.L!=0;h['help']=h.L>0;h['harm']=h.L<0
        m=['u','pos','s','gate','bound','abs']
        for target in ['change','help','harm']:out+=auc(h,t,target,m)
        out+=auc(h[h.change],t+'_direction','help',m)
    pd.DataFrame(out).to_csv('original120.csv',index=False)
if __name__=='__main__':main();old()
