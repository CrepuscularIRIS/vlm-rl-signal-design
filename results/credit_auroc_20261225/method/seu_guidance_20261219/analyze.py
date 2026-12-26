import json,sys,itertools,hashlib
from pathlib import Path
import pandas as pd,numpy as np
base=Path(__file__).resolve().parents[2]/'ideaspark_run/condition-continue-credit/behavior_testbed/seu_20261219'
sys.path.insert(0,str(base))
import panel
from score_sus import score,parse_num
D=Path('receipt')
labels={r['uid']:r for r in map(json.loads,(base/'labels.jsonl').open())}
def parse(z):
 if z['finish']=='length':return None
 s=z['raw'].strip()
 if s.startswith('```') and s.endswith('```'): s=s.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
 try:return json.loads(s)
 except ValueError:return None
def load(m,kind):
 k=m+kind
 pf=json.load(open(D/(k+'.pf')))
 key=lambda r:tuple(r[q] for q in ('uid','arm','level','mode'))
 refs={key(r):r for r in pf}
 rows=list(map(json.loads,(D/(k+'.jsonl')).open()))
 seen=set()
 for r in rows:
  assert all(r[a]==v for a,v in refs[key(r)].items())
  assert r['seed']==int(hashlib.sha256(f"f4|20261219|{r['uid']}|{r['rep']}".encode()).hexdigest()[:7],16)
  seen.add((key(r),r['rep']))
 assert len(rows)==len(seen) and seen==set(itertools.product(refs,range(5 if kind=='panel' else 4)))
 return rows
def ci(tab,b,a='check'):
 v=tab[a]-tab[b]
 rng=np.random.default_rng(20261219)
 vals=np.zeros(10000)
 for d in sorted(set(k.split(':')[0] for k in v.index)):
  s=v[[k.split(':')[0]==d for k in v.index]].to_numpy()
  vals+=rng.choice(s,(10000,len(s))).sum(axis=1)
 lo,hi=np.percentile(vals/len(v),[2.5,97.5])
 return [round(x*100,2) for x in (v.mean(),lo,hi)]+[int((v>0).sum()),int((v<0).sum())]
allrows=[]
for m in ['SFT','SG51','NS8']:
 rows=load(m,'panel')
 for r in rows:
  c=labels[r['uid']]; obj=parse(r)
  s=score(obj,c)
  r.update(model=m,dup=c['duplicate'],valid=int(s['valid']),A=int(s['A'] or 0),B=int(s['B'] or 0),joint=s['joint'],copy=int(s['valid'] and parse_num(obj['B'])==parse_num(c['wrong'])))
 for mode in ['raw','general','check']:
  for rep in range(5):
   rr=[dict(r,answer=parse(r)) for r in rows if r['rep']==rep and r['mode']==mode]
   panel.summarize(list(labels.values()),rr)
 allrows+=rows
df=pd.DataFrame(allrows)
assert (df.nin-df.nt==df.nvis-3).all()
assert df.groupby(['model','uid','level','arm','rep']).nvis.nunique().max()==1
assert (df.nvis>3).all()
df.to_csv('panel_rows.csv',index=False)
basekeys=['model','temp','level','arm','mode']
tot=df.groupby(basekeys)[['valid','A','B','joint','copy']].sum()
tot.to_csv('panel_counts.csv')
print(tot.xs(('high','W'),level=('level','arm')))
p=df[df.temp==.7]
details=p.groupby(['model','uid','level','arm','dup','mode'])[['A','B','joint','copy']].mean().unstack()
details.to_csv('cases.csv')
print('primary delta, 95% interval pp, improved/worse families')
for m in ['SFT','SG51','NS8']:
 t=p[(p.model==m)&(p.level=='high')&(p.arm=='W')]
 tab=t.groupby(['uid','mode']).joint.mean().unstack()
 print(m,ci(tab,'raw'),ci(tab,'general'))
 print(t.groupby(['dup','mode'])[['joint','B','A','copy']].sum())
print('auxiliary counts')
print(p.groupby(['model','arm','level','mode']).joint.sum().unstack())
print('token stats')
print(df.groupby(['model','mode'])[['nin','nout','nvis']].mean().round(2))
print(df.groupby('model').finish.value_counts())
r=pd.DataFrame(load('SG51','real'))
assert r.groupby('uid').imgs.apply(lambda x:len(set(map(tuple,x)))) .max()==1
assert (r.nin-r.nt==r.nvis-r.imgs.map(len)).all()
r['ds']=r.uid.str.split(':').str[0]
r.to_csv('real_rows.csv',index=False)
print('natural')
print(r.groupby('mode')[['y','legal','nin','nout']].agg(['sum','mean']))
print(r.groupby(['ds','mode']).y.sum())
t=r.groupby(['uid','mode']).y.mean().unstack()
t.to_csv('real_by_case.csv')
print(t)
for b in ['raw','general','neutral']:
 print('check -',b,ci(t,b))
print('neutral - raw',ci(t,'raw','neutral'))
print(r[r.uid=='o3bench:283'].groupby('mode').ans.value_counts())
print('prior same seed')
old=pd.read_json('../premise_audit_20261219/probe/receipt/SG51_results.jsonl',lines=True)
j=r.merge(old,left_on=['uid','mode','seed'],right_on=['uid','variant','seed'])
assert len(j)==256
print(j.assign(match=j.ans_x==j.ans_y).groupby('mode')[['match','y_x','y_y']].sum())
if (D/'gpu.tsv').exists():
 g=pd.read_csv(D/'gpu.tsv',header=None)
 print('GPU peaks',g.groupby(0)[1].max())
 for m in ['SFT','NS8','SG51']:
  print(m,int((D/(m+'.finish')).read_text())-int((D/(m+'.start')).read_text()))
