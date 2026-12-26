from echo import *
from itertools import combinations
from sklearn.metrics import roc_auc_score
def null_auc(tag,t,u,real,ctrl,k):
 # Equal proposals per arm. In the 120 panel split both R and C into halves. Use within-real and within-swap reference labels.
 assert np.all(real.shape==ctrl.shape) and real.shape[1]==k*2 and t.fam.is_unique
 idx,n,w=boot(t);out=[]
 perms=np.array([list(c) for c in combinations(range(2*k),k) if c[0]==0])
 ra=real[:,perms].mean(2);rb=real.mean(1)[:,None]*2-ra
 ca=ctrl[:,perms].mean(2);cb=ctrl.mean(1)[:,None]*2-ca
 diff=real.mean(1)-ctrl.mean(1)
 for label,fn in [('nonzero',lambda v:v!=0),('big',lambda v:np.abs(v)>=.125)]:
    y={'real_swap':.5*(fn(ra-ca).astype(float)+fn(rb-cb).astype(float)),'real_real':fn(ra-rb).astype(float),'swap_swap':fn(ca-cb).astype(float)}
    for nm,vals in [('first',slice(0,1)),('all',slice(None))]:
        m={};meta={}
        # u is identical within family; pool per-family counts before computing pair AUC. Within family ties count 1/2.
        for method,z in y.items():
            pos=z[:,vals].mean(1)
            ix=np.argsort(u,kind='stable')
            p=w[:,ix]*pos[ix];q=w[:,ix]*(1-pos[ix])
            ties=np.unique(u,return_counts=True)[1]
            if len(ties)<n:
                j=np.r_[0,np.cumsum(ties)[:-1]]
                p=np.add.reduceat(p,j,axis=1);q=np.add.reduceat(q,j,axis=1)
            v=ratio(((q.cumsum(1)-q*.5)*p).sum(1),q.sum(1)*p.sum(1))
            assert np.isclose(v[0],roc_auc_score(np.concatenate([z[:,vals].ravel(),1-z[:,vals].ravel()])[:z[:,vals].size] if method!='real_swap' else np.concatenate([fn(ra-ca)[:,vals].ravel(),fn(rb-cb)[:,vals].ravel()]),np.repeat(u,z[:,vals].shape[1]) if method!='real_swap' else np.tile(np.repeat(u,z[:,vals].shape[1]),2)))
            m[method]=v;meta[method]=np.mean(pos)
        for method,v in m.items():
            diff=m['real_swap']-v
            out.append(dict(tag=tag,threshold=label,split=nm,method=method,k=k,fam=n,rate=meta[method],auc=v[0],lo=ci(v)[0],hi=ci(v)[1],gap=diff[0],glo=ci(diff)[0],ghi=ci(diff)[1]))
 return out
if __name__=='__main__':
 out=[]
 for tag in ['ia51','da51','ib51','db51','a51','b51']:
    x=read('../evidence_return_20261224/'+tag+'_slots.csv').query('mc==True').sort_values(['fam','j'])
    t=x.drop_duplicates('fam')
    assert len(t)==120 and np.all(x.groupby('fam').P1.nunique()==1)
    out+=null_auc(tag,t,(4*t.P1*(1-t.P1)).values,x.R.values.reshape(-1,8),x.C.values.reshape(-1,8),4)
 a=pd.DataFrame(out);a.to_csv('same_side.csv',index=False)
 print(a.query("threshold=='nonzero' and split=='first'").round(4).to_string(index=False))
