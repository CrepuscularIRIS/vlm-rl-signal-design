from prepare import D,M,prepare,Counter,json,np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import csv
rng=np.random.default_rng(20261219)
R=5000
out=[];pred=[];params={}
def report(data,name,y,scores,fam,metric='auc'):
 f,idx=np.unique(fam,return_inverse=True); nf=len(f)
 W=rng.multinomial(nf,np.full(nf,1/nf),size=R)[:,idx].astype(float)
 W=np.vstack((np.ones(len(y)),W));vals={};mask=np.ones(R+1,bool)
 if metric=='auc':
  y=y.astype(bool)
  if not y.any() or y.all():return
  denom=W[:,y].sum(1)*W[:,~y].sum(1);mask=denom>0
  for label,v in scores.items():
   mat=(v[y,None]>v[None,~y])+0.5*(v[y,None]==v[None,~y])
   a=np.sum((W[:,y]@mat)*W[:,~y],1)
   vals[label]=a[mask]/denom[mask]
   assert abs(vals[label][0]-roc_auc_score(y,v))<1e-10
  pos=int(y.sum())
 elif metric=='mse':
  for label,v in scores.items():vals[label]=(W@((y-v)**2))/W.sum(1)
  pos=''
 else:raise ValueError()
 for label,v in vals.items():
  delta=v-vals['G'];delta2=v-vals.get('GH',v)
  ci=lambda x:list(map(float,np.quantile(x[1:],[.025,.975])))
  lo,hi=ci(v);dl,dh=ci(delta);bl,bh=ci(delta2)
  out.append(dict(set=data,target=name,model=label,metric=metric,n=len(y),families=nf,pos=pos,value=v[0],lo=lo,hi=hi,delta_G=delta[0],dlo=dl,dhi=dh,delta_GH=delta2[0],blo=bl,bhi=bh,reps=len(v)-1))
def paired(data,name,y,scores,u,fam):
 a=[];n=0;fs=[]
 for q in np.unique(u):
  p=(u==q)&y; m=(u==q)&~y
  if not p.any() or not m.any():continue
  n+=p.sum()*m.sum()
  a.append([np.mean((v[p,None]>v[None,m])+.5*(v[p,None]==v[None,m])) for v in scores.values()])
  fs.append(fam[p][0])
 if not fs:return
 f=np.unique(fs);z=np.array([np.mean(np.array(a)[np.array(fs)==k],axis=0) for k in f])
 w=rng.multinomial(len(f),np.full(len(f),1/len(f)),size=R)/len(f)
 vals=np.vstack([z.mean(0),w@z])
 for i,k in enumerate(scores):
  v=vals[:,i];d=v-vals[:,list(scores).index('G')];b=v-vals[:,list(scores).index('GH')]
  lo,hi=np.quantile(v[1:],[.025,.975]);dl,dh=np.quantile(d[1:],[.025,.975]);bl,bh=np.quantile(b[1:],[.025,.975])
  out.append(dict(set=data,target=name,model=k,metric='within',n=n,families=len(f),pos='',value=v[0],lo=lo,hi=hi,delta_G=d[0],dlo=dl,dhi=dh,delta_GH=b[0],blo=bl,bhi=bh,reps=R))
def save(name,ls):
 with (D/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=ls[0].keys());w.writeheader();w.writerows(ls)
rows,X=prepare()
col=lambda k:np.array([r[k] for r in rows])
bank=M/'state_bank_20261218'/'bank'
s,l=[list(map(json.loads,(bank/(name+'.jsonl')).open())) for name in ['state','labels']]
z=np.load(bank/'hidden.npz')
assert z['key'].tolist()==[r['key'] for r in s]==[r['key'] for r in l]
for kind,step in [('G2',17),('G2',16),('G4',16)]:
 data=f'{kind}_{step}'
 te=(col('kind')==kind)&(col('step')==step)
 tr=(col('kind')==kind)&(col('step')<step)&~np.isin(col('fam'),col('fam')[te])
 assert not set(col('fam')[tr])&set(col('fam')[te])
 print('fitting',data,tr.sum(),len(set(col('fam')[tr])),te.sum(),len(set(col('fam')[te])))
 cnt=Counter(col('fam')[tr]);w=np.array([1/cnt[k] for k in col('fam')[tr]])
 g=X['G'][te,0];T=col('t')[te];y=col('Y')[te];fam=col('fam')[te];u=col('uid')[te]
 pp=np.array([i for i,r in enumerate(s) if r['split']=='panel' and r['readout']=='SG16' and bool(r['mc'])==(kind=='G2') and r['family'] not in cnt])
 P={'G':np.array([s[i]['gold'] for i in pp])[:,None],'H':z['H'][pp].astype(float)}
 ph={'G':P['G'][:,0]};scores={'G':g}
 means={};scales={}
 for k,v in X.items():
  std=StandardScaler().fit(v[tr],sample_weight=w)
  means[k]=std.mean_
  scales[k]=std.scale_*np.sqrt(np.average(np.sum(std.transform(v[tr])**2,axis=1),weights=w))
 for name,blocks in [('calG','G'),('H','H'),('A','A'),('GH','GH'),('GHA','GHA')]:
  mu=np.hstack([means[k] for k in blocks]);scale=np.hstack([scales[k] for k in blocks])
  mat=np.hstack([X[k] for k in blocks])
  m=Ridge(alpha=1,solver='cholesky').fit((mat[tr]-mu)/scale,col('t')[tr],sample_weight=w)
  coef=m.coef_/scale; bias=m.intercept_-mu@coef
  params[data+'_'+name]=np.r_[bias,coef]
  scores[name]=np.clip(mat[te]@coef+bias,0,1)
  assert np.allclose(scores[name],np.clip(m.predict((mat[te]-mu)/scale),0,1))
  if 'A' not in blocks:ph[name]=np.clip(np.hstack([P[k] for k in blocks])@coef+bias,0,1)
 for j,ix in enumerate(np.flatnonzero(te)):
  pred.append(dict(set=data,**rows[ix],**{k:v[j] for k,v in scores.items()}))
 report(data,'GT',T,scores,fam,'mse')
 for label,target in [('high70',T>=.7),('high50',T>=.5),('Y',y==1)]:
  report(data,label,target,scores,fam)
  paired(data,label,target,scores,u,fam)
  mask=g<.5
  report(data,label+'_lowG',target[mask],{k:v[mask] for k,v in scores.items()},fam[mask])
  for source in np.unique([q.split(':')[1] for q in u]):
   ix=np.array([q.split(':')[1]==source for q in u])
   report(data,label+'_'+source,target[ix],{k:v[ix] for k,v in scores.items()},fam[ix])
 gain=T-g>(.0621 if kind=='G2' else .01)
 report(data,'rise',gain,{k:v-g for k,v in scores.items()},fam)
 # Raw delta G-G is identically zero. Include non-trivial low-start prediction as comparator.
 report(data,'rise_low_start_control',gain,{**{k:v-g for k,v in scores.items()},'G':-g},fam)
 if data!='G2_16':
  for continued in [False,True]:
   idx=[];truth=[];family=[]
   for j,i in enumerate(pp):
    assert len(l[i]['draws'])==8
    for n,yi in l[i]['draws']:
     if continued and n==0:continue
     idx.append(j);truth.append(yi);family.append(s[i]['family'])
   report(data,'K8_cont' if continued else 'K8_all',np.array(truth),{k:v[idx] for k,v in ph.items()},np.array(family))
save('metrics.csv',out);save('predictions.csv',pred)
np.savez_compressed(D/'probe.npz',**params)
for r in out:
 if r['target'] in ['high70','Y','GT','K8_all','K8_cont','rise_low_start_control'] and r['model'] in ['G','GH','GHA']:
  print(*list(r.values())[:7],' '.join('%+.3f'%x for x in list(r.values())[7:13]))
