from pathlib import Path
import json,csv,numpy as np
from collections import Counter,defaultdict
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from hashlib import sha256
D=Path(__file__).resolve().parent
def save(name,rows):
 with (D/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def panel_labels():
 data=json.loads((D/'panel.json').read_text());bank=defaultdict(list)
 assert len(set(r['family'] for r in data))==len(data)==256
 seeds=set()
 for x in map(json.loads,(D/'draws.jsonl').open()):
  u=x['uid'];a=bank[u]
  assert len(a)==x['rep'] and x['seed'] not in seeds
  assert x['seed']==int(sha256(f'CARTER256-{u}-{len(a)}'.encode()).hexdigest()[:12],16)%(2**31-1)
  assert x['valid'] or x['Y']==0
  assert x['Y'] in (0,1) and len(x['ids'])<=640
  seeds.add(x['seed']);a.append(x)
 assert set(bank)==set(r['uid'] for r in data)
 for r in data:
  a=bank[r['uid']];v=[x for x in a if x['valid']]
  assert len(a)<=24 and len(v)<=8 and (len(a)==24 or (len(v)==8 and a[-1]['valid']))
  r.update(tries=len(a),valid=len(v),k=sum(z['Y'] for z in v),k0=sum(z['Y'] for z in a[:8]),first8=all(z['valid'] for z in a[:8]))
 return data
def fit(data,H,meta):
 N=len(data);assert H.shape==(N,36,2560) and np.isfinite(H).all()
 assert [x['uid'] for x in data]==[x['uid'] for x in meta]
 g=np.array([x['g'] for x in meta]);lp=softmax([x['lp'] for x in meta],axis=1)
 assert np.isfinite(g).all() and min(x['cos'] for x in meta)>.98
 print('min cos',min(x['cos'] for x in meta))
 families=np.array([r['family'] for r in data])
 kind=np.array([r['source'] for r in data])
 valid=np.array([r['valid']==8 for r in data]);complete=np.array([r['first8'] for r in data])
 k=np.array([r['k'] for r in data]);k0=np.array([r['k0'] for r in data])
 print('tries',sum(x['tries'] for x in data),'valid draws',sum(x['valid'] for x in data),'n',sum(valid),'first8',complete.sum())
 print('k-distribution',np.bincount(k[valid],minlength=9))
 for src in sorted(set(kind)):
  print(src,np.bincount(k[valid&(kind==src)],minlength=9))
 params={};res=[];oof=[];boot=np.random.default_rng(20261219)
 reps=5000
 for name,mask,kx in [('valid8',valid,k),('first8_strict',np.ones(N,bool),k0)]:
  y=(kx==0).astype(int);ids=np.flatnonzero(mask);folds=np.full(N,-1)
  scores=dict(all_layers=np.full(N,np.nan),last_layer=np.full(N,np.nan),source_only=np.full(N,np.nan),gold=1-g,continue_prob=lp[:,:3].sum(1))
  for fold,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261219).split(ids,y[ids])):
   tr=ids[it];te=ids[iv];folds[te]=fold
   assert not set(families[tr])&set(families[te])
   for label,x in [('all_layers',H.reshape(N,-1)),('last_layer',H[:,-1]),('source_only',np.stack([kind==s for s in sorted(set(kind))],axis=1))]:
    z=StandardScaler().fit(x[tr].astype(float))
    X=z.transform(x[tr].astype(float));Z=z.transform(x[te].astype(float))
    scale=np.sqrt(np.mean((X**2).sum(1)))
    clf=LogisticRegression(C=1,max_iter=500,class_weight='balanced',tol=1.e-8).fit(X/scale,y[tr])
    assert clf.n_iter_[0]<500
    scores[label][te]=clf.predict_proba(Z/scale)[:,1]
    if name=='valid8' and label in ['last_layer','all_layers']:
     coef=clf.coef_[0]/scale/z.scale_
     params[f'{label}_{fold}']=np.r_[clf.intercept_[0]-coef@z.mean_,coef]
     assert np.allclose(x[te].astype(float)@coef+params[f'{label}_{fold}'][0],clf.decision_function(Z/scale))
  for i in ids:
   r=data[i];oof.append(dict(mode=name,uid=r['uid'],family=r['family'],source=kind[i],fold=folds[i],k=kx[i],first8=r['first8'],tries=r['tries'],**{key:arr[i] for key,arr in scores.items()}))
  subsets={'all':mask}
  if name=='valid8':subsets.update(complete=complete,mc=mask&(kind!='vp'),**{s:mask&(kind==s) for s in sorted(set(kind))})
  for subset,pick in subsets.items():
   for m in ([1,4,5,6,7,8] if subset=='all' else [1,4]):
    pos=np.flatnonzero(pick&(kx==0)); neg=np.flatnonzero(pick&(kx>=m))
    if min(len(pos),len(neg))==0:continue
    pp=boot.multinomial(len(pos),np.ones(len(pos))/len(pos),size=reps).astype(float)
    nn=boot.multinomial(len(neg),np.ones(len(neg))/len(neg),size=reps).astype(float)
    w=(kind[pos,None]==kind[None,neg]);same=w.sum()
    denom=((pp@w)*nn).sum(1)
    indices=np.r_[pos,neg]
    for label,s in scores.items():
     M=.5+.5*np.sign(s[pos,None]-s[None,neg])
     est=M.mean();assert np.isclose(est,roc_auc_score(y[indices],s[indices]))
     dist=((pp@M)*nn).sum(1)/M.size
     ws=((pp@(M*w))*nn).sum(1)
     if label=='all_layers':ref=dist
     lo,hi=np.quantile(dist,[.025,.975]);dl,dh=np.quantile(ref-dist,[.025,.975])
     wl,wh=np.quantile(ws[denom>0]/denom[denom>0],[.025,.975]) if same else (None,None)
     rec1=rec0=ba=None
     if label in ['all_layers','last_layer','source_only']:
      rec1=(s[pos]>=.5).mean();rec0=(s[neg]<.5).mean();ba=(rec1+rec0)/2
      assert np.isclose(ba,balanced_accuracy_score(y[indices],s[indices]>=.5))
     res.append(dict(mode=name,subset=subset,m=m,model=label,n_pos=len(pos),n_neg=len(neg),auroc=est,lo=lo,hi=hi,balanced_acc=ba,recall_require=rec1,recall_solvable=rec0,within_source=M[w].mean() if same else None,pairs=same,wlo=wl,whi=wh,all_minus_this_lo=dl,all_minus_this_hi=dh))
 np.savez_compressed(D/'folds.npz',**params)
 save('metrics.csv',res);save('predictions.csv',oof)
 for r in res:
  if (r['model']=='all_layers' and (r['subset']=='all' or r['m']==4)) or (r['m']==4 and r['subset']=='all'):
   print(*[round(x,4) if isinstance(x,float) else x for x in list(r.values())[:13]])
if __name__=='__main__':
 z=np.load(D/'features.npz')
 fit(panel_labels(),z['H'].astype(np.float32),json.loads(str(z['meta'])))
