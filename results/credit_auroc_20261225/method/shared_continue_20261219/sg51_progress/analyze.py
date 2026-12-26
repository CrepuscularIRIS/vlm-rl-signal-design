from pathlib import Path
from collections import Counter
import gzip,json
D=Path(__file__).resolve().parent
d=json.load(gzip.open(D/'snapshot.json.gz'))
s,b=d['SG51'],d['B51']
assert s.keys()==b.keys() and all((s[u][0],s[u][6])==(b[u][0],b[u][6]) for u in s)
ref=D.parents[2]/'ideaspark_run/condition-continue-credit/think_content_capability_audit_20261206/B51_full.jsonl.gz'
base={a['uid']:[a['benchmark'],int(a['strict']['correct']),a['n_crops'],a['end'],a['gen_tokens']] for a in map(json.loads,gzip.open(ref))}
assert len(base)==8296 and all(base[u]==b[u][:5] for u in b)
print(d['done'],d['total'],len(s),d['n'])
def count(g):
 def stats(x):
  return [sum(x[u][1] for u in g),round(100*sum(x[u][1] for u in g)/len(g),3),round(sum(x[u][2] for u in g)/len(g),3),sum(x[u][2]>=6 for u in g),sum(x[u][2]==11 for u in g),sum(x[u][3]!='answer' for u in g)]
 print(len(g),stats(b),stats(s),sum(s[u][1]>b[u][1] for u in g),sum(s[u][1]<b[u][1] for u in g))
count(list(s))
for k in d['n']:
 g=[u for u in s if s[u][0]==k]
 if g: print(k,end=' '); count(g)
for x in [b,s]:print(Counter(r[3] for r in x.values()))
for v in [1,-1]:
 g=[u for u in b if s[u][1]-b[u][1]==v]
 print(v,Counter((b[u][3],s[u][3]) for u in g),Counter(('more' if s[u][2]>b[u][2] else 'fewer' if s[u][2]<b[u][2] else 'equal') for u in g))
 print(Counter((b[u][2]>=6,s[u][2]>=6) for u in g))
for k in ['fewer','equal','more']:
 g=[u for u in s if ('more' if s[u][2]>b[u][2] else 'fewer' if s[u][2]<b[u][2] else 'equal')==k]
 if g: print(k,end=' ');count(g)
full={k for k,n in d['n'].items() if sum(a[0]==k for a in b.values())==n}
for kk in [full,{'o3bench'},{'hrbench_8k'},set(d['n'])]:
 g=[u for u in b if b[u][0] in kk]
 print('---',len(kk),sorted(kk) if len(kk)==1 else '')
 count(g)
 for x in [b,s]:
  print('n',sorted(Counter(x[u][2] for u in g).items()))
 for f in [lambda u: b[u][2]>=2 and s[u][2]<=1,lambda u:b[u][2] in range(2,6) and s[u][2]<=1,lambda u:b[u][2]>=6 and s[u][2]<=5,lambda u:b[u][2]<=5 and s[u][2]<=5,lambda u:b[u][2]<=1 and s[u][2]>=2,lambda u:b[u][2]==s[u][2]==1]:
  h=[u for u in g if f(u)]
  if h:count(h)
 print('paired',Counter((b[u][3],s[u][3],s[u][1]-b[u][1]) for u in g if b[u][1]!=s[u][1]))
for u in b:
 if u in ['o3bench:207','o3bench:59','o3bench:196','o3bench:303']:print(u,b[u],s[u])
for x in [b,s]:
 print('completed six macro',sum(sum(r[1] for r in x.values() if r[0]==k)/d['n'][k] for k in full)/len(full))
for k in [full,{'o3bench'},{'hrbench_8k'}]:
 for sign in [1,-1]:
  g=[u for u in s if b[u][0] in k and s[u][1]-b[u][1]==sign]
  print(len(k),sign,Counter('fewer' if b[u][2]>s[u][2] else 'equal' if b[u][2]==s[u][2] else 'more' for u in g))
