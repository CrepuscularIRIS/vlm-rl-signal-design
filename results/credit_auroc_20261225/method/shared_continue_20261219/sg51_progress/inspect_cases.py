import json, gzip
from pathlib import Path
D=Path(__file__).resolve().parent
d=json.load(gzip.open(D/'snapshot.json.gz'))
sg={}
for u,rid,y,turns in map(json.loads,(D/'examples.jsonl').open()):
 assert rid==d['SG51_run'] and int(y['correct'])==d['SG51'][u][1] and y['answer']==d['SG51'][u][5]
 sg[u]=turns
assert len(sg)==5
ref=D.parents[2]/'ideaspark_run/condition-continue-credit/think_content_capability_audit_20261206/B51_full.jsonl.gz'
for a in map(json.loads,gzip.open(ref)):
 u=a['uid']
 if u in sg:
  print(u,a['question_prompt'].split('Question: ')[-1].split('Original image')[0][:225],a['gt'])
  for m,t in [('B',[r['text'] for r in a['turns']]),('S',sg[u])]:
   print(m,' '.join(x.replace('\n',' ') for x in t[:-1])[:145],t[-1][-295:])
