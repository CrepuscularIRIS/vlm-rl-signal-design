from pathlib import Path
import pandas as pd,numpy as np,sys,json
base=Path('../../ideaspark_run/condition-continue-credit/sg51_mentor_20261219')
sys.path.insert(0,str(base/'vlm-rl-signal-design/results/signed_gold_20261218'))
import credit
bands=json.loads(next((base/'raw/formal_v1_grpo').glob('signed*/cost_steps.jsonl')).read_text().splitlines()[16])['bands']
p=pd.read_csv('../neutral_kappa_20261219/replay_turns.csv',float_precision='round_trip')
a,b=[p[p.reader==k].reset_index(drop=True) for k in ['raw','neutral']]
assert a[['uid','rep','family','t','n','group','base','kind','y']].equals(b[['uid','rep','family','t','n','group','base','kind','y']])
for x in [a,b]:
 for _,q in x.groupby('uid',sort=False):
  inputs=[];rs=[]
  for _,s in q.groupby('rep',sort=False):
   seq=[s.before.iloc[0],*s.after];assert np.array_equal(s.before,seq[:-1])
   z=(seq,bands[s.kind.iloc[0]],0.)
   inputs.append(z);rs.extend(credit.shift(*credit.windows(*z[:2])))
  assert np.allclose(credit.sg(inputs),q.SG)
  x.loc[q.index,'shared']=rs
  x.loc[q.index,'center']=np.mean(rs)
f=a[['family','uid','rep','n','t','y','kind','group','caption','bbox','policy','base']].copy()
f['gap']=b.after-a.after
f['gap0']=b.before-a.before
f['dgap']=f.gap-f.gap0
f['diff']=a.raw_diff
f['ndiff']=b.raw_diff
assert np.allclose(f.dgap,b.raw_diff-a.raw_diff)
f['flip']=a.SG*b.SG<0
f['direct']=a.raw_diff*b.raw_diff<0
f['window']=a.shared*b.shared<0
f['combined']=np.sign(a.SG+a.base)!=np.sign(b.SG+b.base)
f['source']=np.select([~f.flip,f.direct,f.window],['none','opposite already','after sharing'],'after centering')
f['impact']=abs(a.SG-b.SG)*(a.caption+a.bbox)/a.policy
f['center_alone']=(a.shared-a.center)*(b.shared-a.center)>0
f['countercheck']=(a.shared-b.center)*(b.shared-b.center)>0
f['small']=a.raw_diff.abs().le(a.kind.map(bands))&b.raw_diff.abs().le(b.kind.map(bands))
f['large']=a.raw_diff.abs().gt(a.kind.map(bands))&b.raw_diff.abs().gt(b.kind.map(bands))
f['first']=f.t==1
f['changed']=f.flip&f.center_alone&f.countercheck
f['damp']=(f.t>1)&(f.gap0.abs()>0.1)&(f.gap.abs()<=0.1)
print('counts per replay',len(f),f.family.nunique(),bands)
assert f.flip.sum()==307
print(f.groupby(['source'])[['flip','combined','impact','first','small','large','changed']].sum())
print(f.groupby(['kind','first','y']).agg(n=('t','size'),flip=('flip','sum'),direct=('direct','sum'),combined=('combined','sum'),small=('small','sum')))
print(f[f.flip].groupby(['group','y'])[['flip','impact','first','small','large','changed']].sum())
print('absolute gap >.1',sum(f.gap.abs()>.1),'opposite sign among flips',sum(f.direct&f.flip))
print(pd.crosstab(f.gap.abs()>.1,f.flip))
print('mixed failed and multistep fraction of change',f[(f.group=='mixed')&(f.y==0)&(f.n>=2)].impact.sum()/f.impact.sum())
for name,v in [('first',f['first']),('not opposite',~f.direct),('both strong',f.large),('mixed failed 2+ paths',(f.group=='mixed')&(f.y==0)&(f.n>=2)),('G2',f.kind=='G2')]:
 def share(x,z):
  g=pd.DataFrame(dict(x=x,z=z,f=f.family)).groupby('f').sum().to_numpy(dtype=float)
  h=g[np.random.default_rng(20261219).integers(len(g),size=(10000,len(g)))].sum(axis=1)
  return np.round([np.sum(x)/np.sum(z),*np.nanquantile(h[:,0]/h[:,1],[.025,.975])],4)
 print(name,'n',v.sum(),'flip count',sum(v&f.flip),'of flips',share(v&f.flip,f.flip),'of dose',share(v*f.impact,f.impact))
print('G2 last',pd.crosstab(np.sign(f.gap.where(f.gap.abs()>.1,0)),f.y,values=(f.t.eq(f.n)&f.kind.eq('G2')).astype(int),aggfunc='sum'))
f.to_csv('turns.csv',index=False)
meta=[]
for rank in range(4):
 z=np.load('../commit_attention_20261218/r%d.npz'%rank)
 for m in json.loads(str(z['meta'])):
  if m['step']==17 and m['t']==1 and m['mc'] and 'idx' in m:meta.append(dict(uid=m['uid'],rep=m['i'],oldY=m['Y'],oldT=m['T']))
q=a[(a.t==1)&(a.kind=='G2')].merge(pd.DataFrame(meta),validate='one_to_one')
print('mismatched caches',len(q),sum(q.y!=q.oldY),sum(q.n!=q.oldT),sum((q.y!=q.oldY)|(q.n!=q.oldT)))
print('effect tied to field lengths, amount delta, not a gradient')
for name,v in [('first',f['first']),('only one',f.n==1),('mixed failed later',(f.group=='mixed')&(f.y==0)&(f.t>=2)),('caption',f.caption/(f.caption+f.bbox))]:
 print(name,'proxy by path',share(v*f.impact,f.impact),'total tokens',share(v*f.impact*f.policy,f.impact*f.policy))
print('center flags',sum((~f.direct)&(~f.window)&f.flip),sum(f.changed))
print('flip without local opposition, after sharing both moved in same strict direction',((~f.direct)&f.flip&(a.shared*b.shared>0)).sum())
print('before sharing, same strict direction among final flips',sum(f.flip & (a.raw_diff*b.raw_diff>0)))
print('majority source',a.uid.str.split(':').str[1].value_counts())
