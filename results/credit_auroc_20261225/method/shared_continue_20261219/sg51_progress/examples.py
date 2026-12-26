from pathlib import Path
import json
s=Path('eval_signed_gold_51_20261218_v1_B11')
p=json.loads((s/'plan.json').read_bytes())
ids={'o3bench:207','o3bench:128','hrbench_8k:12','o3bench:219','hrbench_8k:204'}
for t in p['tasks']:
 if ids.intersection(t['uids']):
  for r in map(json.loads,(s/'tasks'/t['name']/'trajectories.jsonl').open()):
   if r['uid'] in ids:
    print(json.dumps([r['uid'],r['run_id'],r['strict'],[a['text'] for a in r['turns']]]))
