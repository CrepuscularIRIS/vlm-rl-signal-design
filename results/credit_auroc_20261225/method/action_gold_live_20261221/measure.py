from pathlib import Path
import json,gzip,numpy as np,pandas as pd
o=Path(__file__).resolve().parent
p=o.parents[1]/'ideaspark_run/condition-continue-credit/sg51_mentor_20261219/raw/formal_v1_grpo'
rows=[];gates={}
for line in gzip.open(o/'snapshot.jsonl.gz','rt'):
 r=json.loads(line)
 if r[1]=='gate':gates[r[0]]=r[2];continue
 rows.append(r)
for tag,name in [('B0','sc_ab_20261204T164351Z_B'),('SG','signed_gold_q4b_20261218_v1')]:
 for l in (p/name/'cost_rollouts.jsonl').open():
  r=json.loads(l)
  if r['step']>42:break
  rows.append([tag,*[r[k] for k in ('step','qid','Y','C','terminal','excluded')]])
d=pd.DataFrame(rows,columns=['arm','step','qid','y','c','terminal','excluded'])
d['y']=d.y.astype(int);d['answer']=(d.terminal=='answer').astype(int)
d['full']=(d.c==5).astype(int)
d['two']=(d.c>=2).astype(int)
d['extra']=(d.c-1).clip(lower=0)
d['bench']=d.qid.str.split(':').str[1]
d['wc']=d.y*d.c;d['fc']=(1-d.y)*d.c
assert d.c.between(0,5).all() and d.y.isin([0,1]).all()
q=d.groupby(['arm','step','qid','bench']).agg(n=('y','size'),right=('y','sum'),crops=('c','sum'),five=('full','sum'),answers=('answer','sum'),excluded=('excluded','sum'),extra=('extra','sum'),two=('two','sum'),wc=('wc','sum'),fc=('fc','sum')).reset_index()
assert len(q)==42*256*4 and q.n.eq(8).all() and q.groupby(['arm','step']).size().eq(256).all()
assert q.groupby(['step','qid']).size().eq(4).all() and q.qid.nunique()==42*256
q['any8']=q.right.gt(0).astype(int);q['all8']=q.right.eq(8).astype(int)
a=q.groupby(['arm','step']).sum(numeric_only=True)
for arm in gates:
 for g in gates[arm]:
  u=a.loc[arm,g['step']]
  assert abs(u.crops/u.n-g['gf']['mean_crops'])<1e-8
  assert abs(u.five/u.n-g['gf']['full_rate'])<1e-8
a.to_csv(o/'steps.csv')
print('Last complete steps')
print((a.right.unstack(0)/2048*100).tail(12).round(2))
print((a.crops.unstack(0)/2048).tail(12).round(3))
def detail(l,r):
 b=q[q.step.between(l,r)]
 print(l,r)
 for name,x in b.groupby('arm'):
  z=x.sum(numeric_only=True)
  print(name,int(z.right),int(z.crops),'acc,c,5,any8,all8,answer,exc,winC,loseC',np.round([z.right/z.n*100,z.crops/z.n,z.five/z.n*100,x.any8.mean()*100,x.all8.mean()*100,z.answers/z.n*100,z.excluded/z.n*100,z.wc/z.right,z.fc/(z.n-z.right)],3))
for l,r in [(1,8),(9,24),(25,32),(33,42),(38,42),(42,42),(1,42)]:detail(l,r)
b=q[q.step.between(33,42)]
print(b.groupby(['arm','bench'])[['n','right','crops','five','any8','all8']].sum())
print('paired',b.groupby(['arm','qid']).right.sum().unstack(0).eval("A-B0").value_counts())
print('delta acc by step',(a.right.unstack(0).eval('A-B0')/2048*100).round(2).to_list())
x=d[d.step.between(33,42)]
print(x.groupby(['arm','bench','terminal']).agg(N=('c','size'),right=('y','sum'),excluded=('excluded','sum'),meanC=('c','mean')).round(3))
print(x.groupby(['arm','bench']).agg(N=('c','size'),right=('y','sum'),answer=('answer','sum'),excluded=('excluded','sum'),meanC=('c','mean')).round(3))
print(x[x.arm=='A'].groupby(['terminal','excluded','c']).y.agg(['sum','size']))
from collections import Counter
tokens=pd.DataFrame(map(json.loads,gzip.open(o/'tokens.jsonl.gz')),columns='arm step qid y c terminal gen pol excluded turns'.split())
test=d[d.arm.isin(['A','B0']) & ((d.step>=33)|(d.terminal=='length'))]
fields='arm step qid y c terminal excluded'.split()
assert Counter(test[fields].itertuples(index=False,name=None))==Counter(tokens[fields].itertuples(index=False,name=None))
first=tokens[(tokens.terminal=='length')&(tokens.c==0)]
assert first.gen.eq(640).all() and first.pol.eq(0).all() and first.turns.eq(0).all() and first.excluded.all()
d['len0']=((d.c==0)&(d.terminal=='length')).astype(int)
d['length']=(d.terminal=='length').astype(int)
d['invalid']=(d.terminal=='invalid').astype(int)
assert d.loc[d.terminal!='answer','y'].sum()==0
assert (d['answer']+d.length+d.invalid).eq(1).all()
d['n']=1
cols=['n','y','c','answer','len0','length','invalid','excluded','full']
by=d.groupby(['arm','step','bench'])[cols].sum().astype(int)
by.to_csv(o/'step42.csv')
z=d[d.step>=33]
print(by[by.index.get_level_values('step')>=33].groupby(['arm','bench']).sum().to_string())
print(z.groupby('arm')[cols].sum().to_string())
print('steps 1–42')
print(d.groupby(['step','arm'])['len0'].sum().unstack().T.to_string())
for label,df in [('1-8',d[d.step<=8]),('9-22',d[d.step.between(9,22)]),('23-32',d[d.step.between(23,32)]),('33-42',z)]:
 print(label,df.groupby('arm')[cols].sum().to_string())
print('within submitted')
print(z[z.terminal=='answer'].groupby(['arm','bench'])[['y','c']].mean())
q1=z[z.arm.isin(['A','B0'])].groupby(['arm','qid']).agg(len0=('len0','sum'),correct=('y','sum'),crops=('c','sum')).unstack(0)
print(q1.groupby(q1['len0']['A'].gt(0)).sum(),q1['len0']['A'].value_counts())
print('unadjusted same-q means paired bootstrap for last ten')
r=np.random.default_rng(20261221)
V=q1.xs('A',axis=1,level=1)-q1.xs('B0',axis=1,level=1)
draw=np.array([V.values[ids].mean(0)/8 for ids in r.integers(len(V),size=(5000,len(V)))])
print(V.mean()/8,np.quantile(draw,[.025,.975],axis=0))
