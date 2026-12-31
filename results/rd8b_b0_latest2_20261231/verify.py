import csv,json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
def rows(name):
 with (p/name).open() as f:return list(csv.DictReader(f))
receipt=json.loads((p/'receipt.json').read_text())
for name,k in [('scores','score'),('paired','paired')]:
 assert hashlib.sha256((p/(name+'.csv')).read_bytes()).hexdigest()==receipt[k+'_hash']
items=rows('items.csv')
assert len(items)==5118==len({(i['model'],i['id']) for i in items})
scores=rows('scores.csv')
for r in rows('paired.csv'):
 b,s=r['bench'],r['subset']
 a,d=[{i['id']:i for i in items if i['model']==m and (b=='Micro' or i['bench']==b) and (s=='all' or s in i['labels'].split('|'))} for m in ('Standard8B','RD8B_B0_51')]
 assert a.keys()==d.keys() and len(a)==int(r['n'])
 assert sum(a[u]['strict']<d[u]['strict'] for u in a)==int(r['up'])
 assert sum(a[u]['strict']>d[u]['strict'] for u in a)==int(r['down'])
 for group in (a,d):
  row,=[v for v in scores if v['bench']==b and v['subset']==s and v['model']==next(iter(group.values()))['model']]
  for field,k in [('strict','correct'),('crops','crops'),('submitted','submitted')]:
   assert sum(int(i[field]) for i in group.values())==int(row[k])
  assert sum(i['cause']=='context_guard' for i in group.values())==int(row['guard'])
 both=[u for u in a if a[u]['submitted']==d[u]['submitted']=='1']
 print(b,s,len(both),*[sum(int(g[u]['strict']) for u in both) for g in (a,d)])
