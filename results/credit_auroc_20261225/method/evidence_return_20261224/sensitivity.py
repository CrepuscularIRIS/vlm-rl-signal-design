"""Exploratory robustness, not independent extra samples."""
from stats import *
import itertools
from scipy.stats import rankdata
def repeat(tag):
 x=pd.read_csv(tag+'_slots.csv').fillna(0).sort_values(['uid','j'])
 assert len(x)==1216 and x.uid.nunique()==152
 spl=list(itertools.combinations(range(8),4))
 mat=np.zeros((8,len(spl)))
 for k,v in enumerate(spl):mat[list(v),k]=.25
 def grid(m):return x[m].values.reshape(-1,8)
 y=(grid('R')-grid('C'))@(.25-mat)>0
 ms=['raw_gate','raw_positive','raw_odds','raw_surplus','raw_soft','raw_weighted','clean_odds','clean_surplus','crop','depend','raw_oddspos']
 out=[]
 for m in ms:
    v=grid(m)@mat
    w=rankdata(v,axis=0)
    n=y.sum(0)
    aa=((y*w).sum(0)-n*(n+1)/2)/(n*(152-n))
    assert abs(roc_auc_score(y[:,0],v[:,0])-aa[0])<1e-8
    out.append(dict(tag=tag,signal=m,fwd=aa[0],rev=aa[-1],avg=aa.mean(),min=aa.min(),p10=np.quantile(aa,.1),p90=np.quantile(aa,.9),max=aa.max()))
 pd.DataFrame(out).to_csv(tag+'_70splits.csv',index=False)
 h=pd.read_csv(tag+'_half.csv')
 stats_=[]
 rng=np.random.default_rng(20261224)
 ii=pd.factorize(h.fam)[0];w=np.vstack([np.ones(152),rng.multinomial(152,[1/152]*152,N)])[:,ii]
 for s in ms:
    # Same number of selected half-panels as the historical binary gate, tied row fractions.
    wt=np.zeros(len(h));gt=(h.raw_gate>0).astype(float).to_numpy()
    for i in range(2):
        mask=h.which==i;v=h.loc[mask,s];k=int(gt[mask].sum());cut=np.sort(v)[-k]
        wt[mask]=1.*(v>cut)+(v==cut)*(k-sum(v>cut))/sum(v==cut)
    assert np.isclose(wt.sum(),gt.sum())
    for col in ['L','J','guide','both']:
        def metric(q):
            return (w@(q*h[col].to_numpy()))/(w@q)
        t=metric(wt);b=metric(gt);lo,hi=np.quantile(t-b,[.025,.975])
        stats_.append(dict(signal=s,target=col,k=sum(gt),mean=t[0],ref=b[0],delta=t[0]-b[0],lo=lo,hi=hi))
 pd.DataFrame(stats_).to_csv(tag+'_heldout_supply.csv',index=False)
if __name__=='__main__':
 for tag in ['b51','a51']:repeat(tag)
