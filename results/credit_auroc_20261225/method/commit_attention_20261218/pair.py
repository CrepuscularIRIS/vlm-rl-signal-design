from data import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import csv

def weights(g):
    cnt=Counter(g)
    return np.array([1./cnt[k] for k in g])
def run():
    a,H,A,R=check()
    u,fam,Y,step=[np.array([r[k] for r in a]) for k in ('uid','family','Y','step')]
    tr=step<17;te=~tr
    assert tr.sum()==1290 and te.sum()==172 and not set(fam[tr])&set(fam[te])
    B=np.array([[r['length'],*r['vis']] for r in a])
    V=A[:,:,:,0,:]
    blocks=dict(H=H,A=V.reshape(len(a),-1),G=A[:,:,:,1,:].reshape(len(a),-1),T=V.sum(-1).reshape(len(a),-1),
                M=V.mean((1,2)),B=B,R=R)
    by=defaultdict(list)
    for i,t in enumerate(u):by[t].append(i)
    ix,jx=np.array([p for rows in by.values() for p in itertools.combinations(rows,2)]).T
    assert np.all(fam[ix]==fam[jx])
    idx=np.where(tr)[0];pred={};results={};params={}
    splits=[(idx,np.where(te)[0])]+[(idx[x],idx[q]) for x,q in GroupKFold(5).split(idx,groups=fam[idx])]
    for fold,(train,test) in enumerate(splits):
        assert not set(fam[train])&set(fam[test])
        sw=weights(fam[train]);feat={};sc={}
        for k,v in blocks.items():
            st=StandardScaler().fit(v[train],sample_weight=sw)
            z=st.transform(v)
            norm=np.sqrt(np.average((z[train]**2).sum(1),weights=sw))
            feat[k]=z/norm;sc[k]=st.scale_*norm
        m=np.isin(ix,train)&np.isin(jx,train)&(Y[ix]!=Y[jx])
        i=ix[m];j=jx[m];w=weights(fam[i])
        if not fold:print('train',len(i),len(set(fam[i])))
        for key in ['H','A','HA','T','M','B','HB','HBA','G','HG','R','RA']:
            X=np.column_stack([feat[k] for k in key])
            d=(X[i]-X[j])*(Y[i]-Y[j])[:,None]
            model=LogisticRegression(C=1.,fit_intercept=False,max_iter=500,tol=1e-7).fit(
                np.vstack([d,-d]),np.r_[np.ones(len(i)),np.zeros(len(i))],sample_weight=np.tile(w/2,2))
            pred.setdefault(key,np.full(len(a),np.nan))[test]=model.decision_function(X[test])
            if not fold:params[key]=model.coef_[0]/np.concatenate([sc[k] for k in key])
            if key in ('H','A','HA'):
                row=LogisticRegression(C=1.,max_iter=500,tol=1e-7).fit(X[train],Y[train],sample_weight=sw)
                pred.setdefault('row'+key,np.full(len(a),np.nan))[test]=row.decision_function(X[test])
    np.savez_compressed(base/'pair_weights.npz',**params)
    ref=json.loads((base.parent/'logit_delta_20261218/paired.json').read_text())
    for subset,label in [(te,'holdout'),(tr,'oof')]:
        mask=subset[ix];unequal=mask&(Y[ix]!=Y[jx])
        i=ix[unequal];j=jx[unequal]
        D=dict(pairs=int(mask.sum()),discordant=len(i),families=len(set(fam[i])),sources=dict(Counter(str(x.split(':')[1]) for x in set(u[i]))))
        print(label,D)
        def ag(z,ids):
            return np.array([z[fam[ids]==t].mean() for t in np.unique(fam[ids])])
        wins={};draws={}
        for k,p in pred.items():
            assert np.isfinite(p).all()
            def evalpairs(i,j):return (1+np.sign((p[i]-p[j])*(Y[i]-Y[j])))/2
            wins[k]=ag(evalpairs(i,j),i);draws[k]=ag(evalpairs(ix[mask],jx[mask]),ix[mask])
            D[k]=dict(paired=ci(wins[k]),all=ci(draws[k]),pooled_pairs=evalpairs(i,j).mean(),
                      auc=roc_auc_score(Y[subset],p[subset],sample_weight=weights(fam[subset])))
            print(k,np.round(D[k]['paired'],4),round(D[k]['auc'],3))
        assert np.isclose(D['H']['paired'][0],ref[label]['pairH']['paired'][0])
        for k,n in [('HA','H'),('A','H'),('HBA','HB'),('HG','H'),('RA','R'),('rowHA','rowH')]:
            D[k+'-'+n]=dict(paired=ci(wins[k]-wins[n]),all=ci(draws[k]-draws[n]))
            print(k+'-'+n,np.round(D[k+'-'+n]['paired'],4))
        results[label]=D
    with (base/'pair_scores.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['uid','slot','family','step','Y',*pred])
        for i,r in enumerate(a):w.writerow([u[i],r['i'],fam[i],step[i],Y[i],*[p[i] for p in pred.values()]])
    (base/'paired.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
