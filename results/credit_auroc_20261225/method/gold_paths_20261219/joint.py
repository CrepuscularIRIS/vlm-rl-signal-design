import pandas as pd,numpy as np,json
from scipy.special import softmax
from scipy.stats import rankdata
from pathlib import Path
p=pd.read_csv('../premise_audit_20261219/probe/paired.csv').set_index(['arm','uid'])
out=[];sr=[];cal=[]
arms=['A51','B51','SG51']
def load(d,a):return [json.loads(x) for x in open(f'receipt_{d}/{a}.jsonl')]
def cost(d,a):
 return int(Path(f'receipt_{d}/{a}.end').read_text())-int(Path(f'receipt_{d}/{a}.start').read_text())
for arm in arms:
 cases=json.load(open(f'cloud/{arm}.json'))
 pf=json.load(open(f'cloud/{arm}_pf.json'))
 old=load('gold',arm);new=load('paths',arm)
 assert len(old)==96 and len(new)==len(open('receipt_paths/'+arm+'.issued').readlines())
 def key(x):return x['uid'],x['variant']
 store={key(x):x for x in old}
 by={(x['uid'],x['k'],x['variant']):x for x in new}
 assert len(store)==96 and len(by)==len(new)==sum(2*len(a['t'])-1 for a in cases)+1
 for x in old+new:assert x['arm']==arm and np.allclose(softmax(x['logits']),x['probs'],atol=1e-12,rtol=0)
 for i,a in enumerate(cases):
  c=a['case'];u=c['uid'];r=p.loc[(arm,u)];T=len(a['t']);gold=c['answer']
  assert r.crops==T and gold==r.ref and r.sha==a['sha'] and r.caption==r.neutral-r.raw
  v=[]
  for k in range(T+1):
   line=dict(uid=u,arm=arm,k=k,T=T,answer=gold)
   for j,s in enumerate(['raw','neutral']):
    z=store[u,s] if k==T else by[u,k,s if k else 'raw']
    assert z['options']==list(c['choices']) and z['pixel']==pf[3*i+j]['pixel'][:k+1]==store[u,'raw']['pixel'][:k+1]
    if k==T:
     assert all(z[b]==v0 for b,v0 in pf[3*i+j].items())
     if not i and not j:
      x=by[u,k,s];assert x['tokens']==z['tokens'] and x['pixel']==z['pixel']
      cal.append(max(abs(np.array(x['probs'])-z['probs'])))
    else:assert z['T']==T
    line[s]=z['probs'][z['options'].index(gold)]
    line[s+'_top']=z['options'][np.argmax(z['probs'])]
    line[s+'_step']=line[s]-sr[-1][s] if k else np.nan
   line['gap']=line['neutral']-line['raw'];sr.append(line);v.append([line['raw'],line['neutral'],line['gap']])
  raw,m,d=np.array(v).T
  obs=dict(arm=arm,uid=u,bench=r.bench,family=r.sha,T=T,submitted=r.submitted,ref=r.ref,Fraw=r.raw,Fneutral=r.neutral,Fdelta=r.caption/4,Fsupp=r.supplement,root=raw[0],gap=d[-1],prev=d[-2],previous_max=max(d[:-1]),last_change=d[-1]-d[-2])
  for name,w in [('r',raw),('m',m)]:
   obs.update({name+'last':w[-1],name+'prev':w[-2],name+'peak':max(w[1:]),name+'draw':max(w[1:])-w[-1],name+'rise':w[-1]-w[-2],name+'retake':any((w[1:-1]>=.7)&(w[2:]<.7)) and w[-1]>=.7})
  out.append(obs)
 print(arm,len(new),cost('paths',arm),cost('gold',arm))
print('max prob error',cal)
a=pd.DataFrame(out).sort_values(['bench','uid','arm']).reset_index(drop=True)
assert a.family.nunique()==32 and len(a)==96 and a.groupby('bench').uid.nunique().eq(16).all()
s=pd.DataFrame(sr);s.to_csv('three_arm_steps.csv',index=False);a.to_csv('three_arm.csv',index=False)
print('points',len(s),'repeats',a.Fdelta.value_counts().to_dict())
rng=np.random.default_rng(20261219)
ids=((rng.integers(0,16,(3000,2,16))+np.array([0,16])[None,:,None]).reshape(-1,32,1)*3+np.arange(3)).reshape(-1,96)
def rho(x,y):
 x=rankdata(x,axis=-1,nan_policy='omit');y=rankdata(y,axis=-1,nan_policy='omit')
 x-=np.nanmean(x,axis=-1,keepdims=True);y-=np.nanmean(y,axis=-1,keepdims=True)
 with np.errstate(invalid='ignore'):return np.nansum(x*y,axis=-1)/np.sqrt(np.nansum(x*x,axis=-1)*np.nansum(y*y,axis=-1))
results=[]
for mask,name in [(a['T']>=1,'all'),(a['T']>=2,'multi')]+[(a.arm==v,v) for v in arms]+[(a.bench==v,v) for v in a.bench.unique()]:
 for key in ['gap','prev','previous_max','last_change','rlast','mlast','rdraw','mdraw','rrise','mrise']:
  x=a[key].where(mask).values;y=a.Fdelta.where(mask).values
  rs=rho(x[ids],y[ids]);l,h=np.nanquantile(rs,[.025,.975])
  results.append(dict(sample=name,metric=key,n=mask.sum(),rho=rho(x,y),lo=l,hi=h,valid=len(rs[np.isfinite(rs)])))
b=pd.DataFrame(results);b.to_csv('three_arm_correlations.csv',index=False)
print(b[(b['sample']=='all')|b.metric.isin(['gap','prev'])].round(3).to_string(index=False))
for f in ['gap','prev']:
 print(pd.crosstab(np.select([a[f]>.1,a[f]<-.1],['up','down'],'flat'),np.sign(a.Fdelta)))
for u in ['o3bench:283','o3bench:95']:
 print(s[s.uid==u].groupby('arm')[['raw','neutral']].agg(lambda x:' '.join(f'{v:.3f}' for v in x)).to_string())
print(a[a.Fdelta!=0][['arm','uid','T','Fraw','Fneutral','gap','prev','rlast','mlast','rpeak','mpeak']].round(3).to_string(index=False))
