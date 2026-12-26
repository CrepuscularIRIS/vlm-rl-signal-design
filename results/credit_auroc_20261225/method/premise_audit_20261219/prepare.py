from paths import *
import csv,gzip,re
ref={x['uid']:x for x in csv.DictReader(open(C/'success_cost_ab_20261204/receipts/B_step51/B11_A51_B51_paired.csv'))}
plan=json.load(open(next(G.glob('eval*/plan.json'))))
assert plan['cases_sha256']==hashlib.sha256(next(G.glob('eval*/cases.jsonl')).read_bytes()).hexdigest()
assert Q.keys()==ref.keys()==B.keys() and len(Q)==8296
D={k:{} for k in Q}
def store(m,a):
 u=a['uid'];q=Q[u]
 assert u not in seen and not a.get('error') and a['benchmark']==q['benchmark'] and a['images']==q['images'] and a['gt']==q['answer'],(u,m)
 seen.add(u)
 n=a['n_crops'];ts=a['turns'];y=int(a['strict']['correct'])
 if m!='SG51':
  x=ref[u];assert (n,y,a['end'])==(int(x[m+'_crops']),int(x[m+'_correct']),x[m+'_end'])
 if m=='B51':assert y==B[u]['correct'] and n==B[u]['crops']
 assert len(ts)==n+1 and len(a['boxes_abs'])==n
 assert 0<=n<=11
 src=[(t.get('parsed') or {}).get('source') for t in ts[:n]]
 texts=[t['text'] for t in ts]
 d=dict(n=n,b=a['boxes_abs'],src=src,y=y,end=a['end'],t=texts,a=a['strict']['answer'],run=a['run_id'],sizes=a['presented_images'])
 D[u][m]=d
for arm,f in [('A51','a51.jsonl.gz'),('B51','natural.jsonl.gz')]:
 seen=set()
 for m,a in map(json.loads,gzip.open(R/f)):
  if m==arm: store(m,a)
 assert len(seen)==8296
seen=set()
with gzip.open('sg.gz') as f:
 run,sha,seed,nn=json.loads(next(f));assert sha==plan['cases_sha256'] and seed==plan['seed'] and nn==plan['n']
 for a in map(json.loads,f):
  assert a['run_id']==run;store('SG51',a)
for m in ['A51','B51','SG51']:
 rows=[d[m] for d in D.values() if m in d]
 assert len({r['run'] for r in rows})==1
 print(m,len(rows),sum(1-x['y'] for x in rows),collections.Counter(x['end'] for x in rows),collections.Counter(s for x in rows for s in x['src']).most_common(9))
for u,ds in D.items():
 for m,x in ds.items():
  if len(B[u]['imgs'])>1 and x['n']>0:
   print(u,x['src'][:4],x['sizes'][:3],x['t'][0][-120:]);break
 else:continue
 break
with gzip.open('cache.tmp','wt',compresslevel=2) as f:json.dump(D,f,ensure_ascii=False)
os.replace('cache.tmp','cache.gz')
