from pathlib import Path
import json,sys,gzip,hashlib
s=Path('eval_signed_gold_51_20261218_v1_B11')
b=Path('eval_sc_ab_20261204T164351Z_B_B11')
def load(p):return json.loads(p.read_bytes())
def get(p):
 plan=load(p/'plan.json')
 prov=load(p/'run_provenance.json')
 assert hashlib.sha256((p/'plan.json').read_bytes()).hexdigest()==prov['plan_sha256']
 return plan,prov
P,S=get(s)
Q,B=get(b)
assert P['tasks']==Q['tasks'] and P['n']==Q['n'] and S['arm']=='SG51'
tasks=[t for t in P['tasks'] if (s/'tasks'/t['name']/'summary.json').exists() and load(s/'tasks'/t['name']/'summary.json')['complete']]
out={'total':len(P['tasks']),'done':len(tasks),'n':P['n'],'tasks':[t['name'] for t in tasks]}
for root,arm,prov in [(s,'SG51',S),(b,'B51',B)]:
 rows={}
 for task in tasks:
  path=root/'tasks'/task['name']
  assert load(path/'summary.json')['complete']
  for line in (path/'trajectories.jsonl').open():
   a=json.loads(line); u=a['uid']
   assert a['run_id']==prov['run_id'] and a['model_id']=='B' and u in task['uids'] and u not in rows and a.get('error') is None
   assert len(a['turns'])<=12 and 0<=a['n_crops']<=11
   rows[u]=[a['benchmark'],int(a['strict']['correct']),a['n_crops'],a['end'],a['gen_tokens'],a['strict'].get('answer'),a.get('gt'),a['strict'].get('rule')]
 assert set(rows)=={u for t in tasks for u in t['uids']}
 out[arm]=rows
 out[arm+'_run']=prov['run_id']
sys.stdout.buffer.write(gzip.compress(json.dumps(out,ensure_ascii=False).encode(),mtime=0))
