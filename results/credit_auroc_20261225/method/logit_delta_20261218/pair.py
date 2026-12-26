"""Fold-safe diagnostic, never treat pairwise logits as calibrated values."""
import csv,json,gzip,itertools
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
base=Path(__file__).resolve().parent
cc=base.parents[1]/'ideaspark_run/condition-continue-credit'
bank=base.parent/'state_bank_20261218/bank'
def read(p):return list(map(json.loads,p.open()))
def dump(name,obj):(base/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def ci(v):
    v=np.asarray(v,float);n=len(v)
    if n==0:return None
    bs=np.random.default_rng(20261218).integers(n,size=(10000,n))
    return np.stack([v.mean(0),*np.quantile(v[bs].mean(1),[.025,.975],axis=0)],-1).tolist()
def acc(v):return (1+np.sign(v))/2
def run():
    a,y=[read(bank/(k+'.jsonl')) for k in ('state','labels')]
    f=np.load(bank/'hidden.npz');h=f['H']
    assert [x['key'] for x in a]==[x['key'] for x in y]==f['key'].tolist()
    ordered=json.load((base/'ordered.json').open())
    orig=defaultdict(list)
    for tag,t,u,yy,n,end,*_ in map(json.loads,gzip.open(cc/'signed_gold_8_20261218_v1/review16/raw/rollouts.jsonl.gz')):
        if tag=='SG16' and t in (15,16):orig[u].append([n,yy,end])
    assert len(ordered)==len(orig)==512 and all(sorted(ordered[u])==sorted(v) for u,v in orig.items())
    print('G8 C order differs',sum([x[0] for x in ordered[u]]!=[x[0] for x in rows] for u,rows in orig.items()))
    data=[]
    for j,(r,v) in enumerate(zip(a,y)):
        if r['split']=='fit':
            assert ordered[r['uid']][r['sample']][:2]==[v['N']+1,v['Y']]
        if r['split']=='panel' or v['N']<=0:continue
        data.append((r['uid'],r['family'],r['sample'],v['Y'],v['N'],r['lp'],h[j],r['step'],j))
    for rank in range(4):
        z=np.load(base.parent/f'horizon_g8_20261218/r{rank}.npz')
        for r,v in zip(json.loads(str(z['meta'])),z['h'],strict=True):
            if r['i']<2:continue
            n,w,_=ordered[r['uid']][r['i']]
            assert n==r['counts'][r['i']] and n>1 and r['step'] in (15,16)
            data.append((r['uid'],r['family'],r['i'],w,n-1,r['lp'],v,r['step'],-1))
    u,fam,slot,Y,N,lp,H,step,j=map(np.array,zip(*data))
    H=H.astype(float);tr=step<17;te=~tr
    assert len(set(zip(u,slot)))==len(u) and tr.sum()==1290 and te.sum()==172
    assert not set(fam[tr])&{x['family'] for x in a if x['split']!='fit'}
    blocks=dict(L=np.column_stack([lp-lp.mean(1,keepdims=True),softmax(lp,axis=1)]),H=H)
    by=defaultdict(list)
    for i,t in enumerate(u):by[t].append(i)
    ix,jx=np.array([pair for rows in by.values() for pair in itertools.combinations(rows,2)]).T
    assert np.all(fam[ix]==fam[jx])
    def weights(g):
        cnt=Counter(g)
        return np.array([1/cnt[x] for x in g])
    results={};pred={}
    gkf=GroupKFold(5)
    idx=np.where(tr)[0]
    splits=[(idx,np.where(te)[0])]+[(idx[x],idx[q]) for x,q in gkf.split(idx,groups=fam[idx])]
    for split,(train,test) in enumerate(splits):
        assert not set(fam[train])&set(fam[test])
        sw=weights(fam[train])
        feat={}
        for k,v in blocks.items():
            z=StandardScaler().fit(v[train],sample_weight=sw).transform(v)
            feat[k]=z/np.sqrt(np.average((z[train]**2).sum(1),weights=sw))
        for mode in ('row','pair','length'):
            if mode!='row':
                m=np.isin(ix,train)&np.isin(jx,train)
                if mode=='pair':m&=Y[ix]!=Y[jx]
                ii=ix[m];jj=jx[m]
                if not split:print(mode,'train pairs',len(ii),len(set(fam[ii])))
                w=weights(fam[ii])
            for key in ['L','H','LH']:
                X=np.column_stack([feat[k] for k in key])
                if mode=='row':
                    model=LogisticRegression(C=1.,max_iter=500,tol=1e-7).fit(X[train],Y[train],sample_weight=sw)
                elif mode=='pair':
                    d=(X[ii]-X[jj])*(Y[ii]-Y[jj])[:,None]
                    model=LogisticRegression(C=1.,fit_intercept=False,max_iter=500,tol=1e-7).fit(np.vstack([d,-d]),np.r_[np.ones(len(ii)),np.zeros(len(ii))],sample_weight=np.tile(w/2,2))
                else:
                    model=Ridge(alpha=1.,fit_intercept=False,solver='cholesky').fit(X[ii]-X[jj],N[ii]-N[jj],sample_weight=w)
                pred.setdefault(mode+key,np.full(len(u),np.nan))[test]=model.predict(X[test]) if mode=='length' else model.decision_function(X[test])
    assert all(np.isfinite(q).all() for q in pred.values())
    for subset,label in [(te,'holdout'),(tr,'oof')]:
        mask=subset[ix];unequal=mask&(Y[ix]!=Y[jx])
        i=ix[unequal];k=jx[unequal]
        D={'pairs':int(sum(mask)),'n':len(i),'families':len(set(fam[i])),'questions':len(set(u[i]))}
        print(label,D)
        def average(z,ids):
            return np.array([z[fam[ids]==t].mean() for t in np.unique(fam[ids])])
        s={name:v for name,v in pred.items() if 'length' not in name}
        if label=='holdout':s['G']=np.array([r['gold'] for r in a])[j]
        A={}
        for key,v in s.items():
            A[key]=average(acc((v[i]-v[k])*(Y[i]-Y[k])),i)
            m=ix[mask];n=jx[mask]
            D[key]=dict(paired=ci(A[key]),all=ci(average(acc((v[m]-v[n])*(Y[m]-Y[n])),m)),pooled=roc_auc_score(Y[subset],v[subset],sample_weight=weights(fam[subset])))
        for name in ('L','H','LH'):D['diff'+name]=ci(A['pair'+name]-A['row'+name])
        results[label]=D
        print({k:np.round(v['paired'] if type(v)==dict else v,3).tolist() for k,v in D.items()})
    orig_idx={int(v):i for i,v in enumerate(j) if v>=0}
    with (base.parent/'horizon_check_20261218/matched.csv').open() as inp:rows=list(csv.DictReader(inp))
    i,k=[np.array([orig_idx[int(row[f])] for row in rows]) for f in ('i','j')]
    assert np.all(u[i]==u[k]) and np.all(te[i])
    d=N[i]-N[k];results['matched_N']={}
    for name in ['lengthL','lengthH','lengthLH']:
        v=pred[name];err=(v[i]-v[k]-d)**2
        results['matched_N'][name]=dict(mse=ci(average(err,i)),diff_zero=ci(average(err-d*d,i)))
    print('matched N',results['matched_N'])
    dump('paired.json',results)
    with (base/'scores.csv').open('w') as fp:
        writer=csv.writer(fp);writer.writerow(['uid','sha','slot','step','Y','N',*pred])
        for i in range(len(u)):writer.writerow([u[i],fam[i],slot[i],step[i],Y[i],N[i],*[v[i] for v in pred.values()]])
if __name__=='__main__':run()
