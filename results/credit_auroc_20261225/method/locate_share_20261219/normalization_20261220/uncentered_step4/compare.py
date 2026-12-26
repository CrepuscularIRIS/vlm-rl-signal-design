import json, gzip, math, collections, statistics as st, struct
import numpy as np
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
data=list(map(json.loads,gzip.open(root/'sample.jsonl.gz')))
arms=collections.defaultdict(list)
for arm,s,qid,y,c,*_ in map(json.loads,gzip.open(root/'../../k0_pure_audit_20261220/rollouts.jsonl.gz')):
 if s<=4 and arm in 'BK':arms[arm].append((s,qid,y,c))
groups=collections.defaultdict(list)
for r in data:
 arms['new'].append((r['step'],r['qid'],r['Y'],r['C']))
 groups[r['step'],r['qid']].append(r)
assert len(groups)==1024 and all(len(g)==8 for g in groups.values())
for a in arms.values():assert collections.Counter((s,q) for s,q,y,c in a)=={k:8 for k in groups}
for steps in [(1,),(2,),(3,),(4,),(3,4),(1,2,3,4)]:
 print(steps)
 means={}
 for tag in ['B','K','new']:
  qry=collections.defaultdict(list)
  for s,q,y,c in arms[tag]:
   if s in steps:qry[s,q].append((c,y,c==1,c>=4,c==5,c==1 and y,c==1 and not y))
  means[tag]=np.array([np.mean(qry[k],axis=0) for k in sorted(qry)])
  print(tag,means[tag].mean(0).round(5))
 if len(steps)>1:
  d=means['new']-means['K']
  rng=np.random.default_rng(20261220)
  boot=np.vstack([d[rng.integers(len(d),size=(100,len(d)))].mean(1) for _ in range(50)])
  print('new-K paired qid',d.mean(0).round(5),np.quantile(boot,[.025,.975],axis=0).round(5))
vals=[];ratios=[];const=0;caps=0
def f(x):return struct.unpack('f',struct.pack('f',x))[0]
for (s,q),rows in groups.items():
 turns=[(i,x,r['fw']['base'],z,ad) for r in rows if r.get('fw') for i,(x,z,ad) in enumerate(zip(r['fw']['r'],r['fw']['z'],r['fw']['actual_delta'],strict=True))]
 if not turns:continue
 v=[t[1] for t in turns]
 mu=math.fsum(v)/len(v)
 sig=math.sqrt(math.fsum((x-mu)**2 for x in v)/len(v))
 scale=max(math.hypot(sig,mu)+1e-6,max(map(abs,v))/5)
 caps+=scale>math.hypot(sig,mu)+1e-6
 if min(v)==max(v): const+=1
 else:ratios.append((sig+1e-6)/scale)
 for i,x,b,z,ad in turns:
  pre=0 if min(v)==max(v) or abs(x)<=4*math.ulp(1.) else x/(sig+1e-6)
  assert abs(z-max(-5,min(5,pre)))<1e-10 and f(b+z)==b+ad
  r=x/scale if abs(x)>4*math.ulp(1.) else 0
  vals.append((s,i,x,b,z,r,abs(pre)>5,f(b+z),f(b+r),f(b+z)*f(b+r)<0))
a=np.array(vals)
print('N,constant,caps,ratio',len(ratios),const,caps,np.quantile(ratios,[.1,.25,.5,.75,.9]),sum(x>=.9 for x in ratios),sum(x<=.5 for x in ratios))
for m in [a,a[a[:,1]==0],a[a[:,1]>0],a[a[:,0]>1],a[a[:,0]>2]]:
 print('n clip flipped_total',len(m),int(m[:,6].sum()),int(m[:,9].sum()))
 for j in [4,5]:
  print('u,rms,positive,negative,fail_flip,success_flip',m[:,j].mean(),np.mean(m[:,j]**2)**.5,sum(m[:,j]>0),sum(m[:,j]<0),sum((m[:,3]<0)&(m[:,j+3]>0)),sum((m[:,3]>0)&(m[:,j+3]<0)))
print('3-4 actual one vs many')
for tag in ['B','K','new']:
 print(tag,[(j, sum((c==j) for s,q,y,c in arms[tag] if s>2),sum((c==j and y) for s,q,y,c in arms[tag] if s>2)) for j in range(6)])
counts=collections.Counter()
for (s,q),rows in groups.items():
 if s<=2:continue
 turns=[(x,r['fw']['base'],z) for r in rows if r.get('fw') for x,z in zip(r['fw']['r'],r['fw']['z'],strict=True)]
 if not turns: continue
 v=[t[0] for t in turns];counts["n"]+=len(v)
 if min(v)==max(v):counts['constant_turns']+=len(v);continue
 mu=math.fsum(v)/len(v)
 sig=math.sqrt(math.fsum((x-mu)**2 for x in v)/len(v))
 scale=max(math.hypot(sig,mu)+1e-6,max(map(abs,v))/5)
 counts['nonconst']+=1; counts['scale90']+=int((sig+1e-6)/scale>=.9)
 counts['mupos']+=int(mu>0)
 for x,b,z in turns:
  old=max(-5,min(5,(x-mu)/(sig+1e-6))) if abs(x-mu)>4*math.ulp(1.) else 0.
  counts['old_new_proc_flip']+=int(x*old<0)
  counts['old_new_total_flip']+=int(f(b+z)*f(b+old)<0)
  counts['changed_positive']+=int(z>old)
  counts['changed_negative']+=int(z<old)
  counts['old_clip']+=int(abs(old)==5)
  counts['1_choice_clips']+=int(abs(z)==5)
print(counts)
