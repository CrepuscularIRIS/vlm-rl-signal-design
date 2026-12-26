import gzip,json,hashlib,sys
from pathlib import Path
d=Path('eval_signed_gold_51_20261218_v1_B11')
v=json.load(open(d/'run_provenance.json'))
p=json.load(open(d/'plan.json'))
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(d/'plan.json')==v['plan_sha256'] and sha(d/'cases.jsonl')==p['cases_sha256'] and p['budgets']['tools']==11 and v['arm']=='SG51'
ids=set()
with gzip.open(sys.stdout.buffer,'wt',compresslevel=3) as o:
 o.write(json.dumps([v['run_id'],p['cases_sha256'],p['seed'],p['n']])+'\n')
 for t in p['tasks']:
  f=d/'tasks'/t['name']
  if not (f/'summary.json').exists() or not json.load(open(f/'summary.json'))['complete']: continue
  seen=set()
  for a in map(json.loads,open(f/'trajectories.jsonl')):
   u=a['uid'];assert u not in ids and u in t['uids'] and a['run_id']==v['run_id'] and not a.get('error')
   ids.add(u);seen.add(u)
   o.write(json.dumps(a,ensure_ascii=False)+'\n')
  assert seen==set(t['uids'])
print(len(ids),file=sys.stderr)
