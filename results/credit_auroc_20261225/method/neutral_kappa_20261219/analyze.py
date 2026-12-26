from pathlib import Path
import json,sys,math,itertools
import numpy as np,pandas as pd
from collections import Counter,defaultdict
from credit import kappa_group
from history import hist
import importlib.util
spec=importlib.util.spec_from_file_location('sg',hist.parents[3]/'vlm-rl-signal-design/results/signed_gold_20261218/credit.py')
sg=importlib.util.module_from_spec(spec);spec.loader.exec_module(sg)
R=Path('receipts')
def read(p):return list(map(json.loads,p.open()))
def load():
 orig=defaultdict(list)
 for x in map(json.loads,hist.open()):
  if x['step']==17:orig[x['qid']].append(x)
  if x['step']>17:break
 bands=read(hist.parent/'cost_steps.jsonl')[16]['bands']
 for rank in range(4):
  src=json.loads((R/f'panel{rank}.json').read_text())
  old=json.loads((Path('../sg_neutral_speed_20261219/receipts')/f'panel{rank}.json').read_text())
  assert src==old
  a,b=[read(R/f'paths{rank}_{v}.jsonl') for v in ['raw','neutral']]
  assert len(a)==len(b)==128
  for i,(uid,sha) in enumerate(src['sources']):
   pair=[x[i*8:(i+1)*8] for x in (a,b)]
   for x,y in zip(*pair,strict=True):
    assert {k:v for k,v in x.items() if k!='gold'}=={k:v for k,v in y.items() if k!='gold'}
    assert uid==x['qid'] and (x['gold'] is None)==(y['gold'] is None)
   ts=orig[uid]
   def info(t,g):
    return (t['Y'],t['terminal'],t['excluded'],t['kind'],t['n'] if g else t['C'],t['status']=='ready' if g else t.get('fw') is not None)
   assert Counter(info(t,True) for t in pair[0])==Counter(info(t,False) for t in ts)
   # Frozen base is invariant within (question, outcome, crop count, eligibility).
   group='ac' if sum(t['Y'] for t in ts)==8 else 'aw' if not sum(t['Y'] for t in ts) else 'mixed'
   for name,g in zip(['raw','neutral'],pair):
    vals=[x['gold'] for x in g]
    tau,kap=kappa_group(vals);_,plain=kappa_group(vals,False)
    ref=[v for v in vals if v]
    values=sg.sg([(v,bands[g[0]['kind']],0.) for v in ref])
    pos=0
    for x,k,l in zip(g,kap,plain,strict=True):
     if not k:continue
     prev={t['fw']['base'] for t in ts if info(t,False)==info(x,True)}
     assert len(prev)==1
     base=prev.pop()
     z=values[pos:pos+len(k)];pos+=len(k)
     assert x['policy']>=sum(sum(m) for m in x['counts'])
     for j,(delta,score,v,p,counts) in enumerate(zip(np.diff(x['gold']),z,k,l,x['counts'],strict=True)):
      yield dict(uid=uid,family=sha,rank=rank,reader=name,rep=x['rep'],kind=x['kind'],y=x['Y'],group=group,n=x['n'],t=j+1,
       base=base,before=x['gold'][j],after=x['gold'][j+1],raw_diff=delta,SG=score,kappa=v,unfloored=p,tau=tau,caption=counts[0],bbox=counts[1],policy=x['policy'])
    assert pos==len(values)
def summarize(d):
 assert d.uid.nunique()==63 and d.groupby(['uid','rep','t']).size().eq(2).all()
 a,b=[d[d.reader==r].reset_index(drop=True) for r in ['raw','neutral']]
 keys=['uid','rep','t','base','n']
 assert a[keys].equals(b[keys]) and np.allclose(a.before[a.t==1],b.before[b.t==1],atol=.1)
 print('question coverage',d.family.nunique(),a.groupby('group').uid.nunique().to_dict(),'eligible',len(a),a[['uid','rep']].drop_duplicates().shape[0], 'root max diff',abs(a.before-b.before)[a.t==1].max())
 out=[]
 for reader,g in d.groupby('reader'):
  for col,lam in [('SG',1.),('unfloored',.4),('kappa',.3),('kappa',.4),('kappa',.5)]:
   for name,c in [('all',g),('one',g[g.n==1]),('multiple',g[g.n>1]),('G2',g[g.kind=='G2']),('G4',g[g.kind=='G4'])]:
    delta=(c.base+c[col]*lam).astype('float32')-c.base
    w=c.assign(adv_adj=abs(delta),after_adv=c.base+delta)
    path=w.groupby(['uid','rep']).adv_adj.sum()
    f=w[(w.y==0)&(w.base<0)]
    ac=w[(w.group=='ac')&(w.base!=0)&(w[col]!=0)]
    tiny=w[(w.n==1)&(w.raw_diff.abs()<=.001)&(w.raw_diff!=0)]
    cap=(w.caption*w.adv_adj).sum();box=(w.bbox*w.adv_adj).sum()
    out.append(dict(reader=reader,method=col,lam=lam,slice=name,paths=len(path),turns=len(w),mass=path.mean(),mass_per_turn=abs(delta).mean(),
      l1seq=((w.caption+w.bbox)*w.adv_adj/w.policy).sum()/len(path),cap=cap,box=box,
      small=len(tiny),small_full=(tiny[col].abs()>=1-1e-9).sum(),fail=len(f),flipped=(f.after_adv>0).sum(),
      reduced=(f.after_adv>f.base).sum(),ac_overlap=len(ac),ac_opposite=(ac[col]*ac.base<0).sum(),ac_b_wins=(ac.after_adv*ac[col]<0).sum()))
 df=pd.DataFrame(out);df.to_csv('dose.csv',index=False)
 print(df[(df['slice']=='all')|((df['slice'].isin(['one','multiple']))&df.lam.isin([1,.4]))].round(5).to_string(index=False))
 both=[]
 for name,ix in [('all',a.t>0),('first',a.t==1),('later',a.t>1),('G2',a.kind=='G2'),('G4',a.kind=='G4'),('mixed_fail',(a.y==0)&(a.base<0))]:
  x=a[ix];y=b[ix]
  rev=x.kappa*y.kappa<0
  strong=(x.raw_diff.abs()>.05)&(y.raw_diff.abs()>.05)
  q=pd.DataFrame(dict(family=x.family,rev=rev.astype(float),change=abs(y.kappa)-abs(x.kappa))).groupby('family').mean()
  idx=np.random.default_rng(20261219).integers(len(q),size=(5000,len(q)))
  stats=np.quantile(q.values[idx].mean(1),[.025,.975],axis=0)
  both.append(dict(panel=name,families=len(q),turns=len(x),opposite=rev.sum(),positive_raw_negative_neutral=((x.kappa>0)&(y.kappa<0)).sum(),strong=strong.sum(),strong_opp=(rev&strong).sum(),revmean=q.rev.mean(),lo=stats[0,0],hi=stats[1,0],delta_abs=q.change.mean(),dlo=stats[0,1],dhi=stats[1,1]))
 m=pd.DataFrame(both);m.to_csv('changes.csv',index=False);print(m.round(4).to_string(index=False))
if __name__=='__main__':
 d=pd.DataFrame(load());d.to_csv('replay_turns.csv',index=False);summarize(d)
