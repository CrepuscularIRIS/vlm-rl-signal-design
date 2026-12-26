from pathlib import Path
import sys,json,gzip
out=gzip.open(sys.stdout.buffer,'wt')
for arm,tag in zip(('A','K0'),sys.argv[1:]):
 d=Path(tag)
 if not d.exists():continue
 gates=[json.loads(x) for x in (d/'stage_gate.jsonl').open()][:42]
 assert [g['step'] for g in gates]==list(range(1,43))
 for g in gates:
  assert not g.get('early_stop') and all(x['grad_finite'] and x['frozen_unchanged'] and (x['parameter_delta']>0)==(g['step']>1) for x in g['actor'])
  if arm=='A':
   c=g['gf']
   assert c['placement']=='bbox_source' and c['rho']==c['transfers']==0
   assert c['h_tokens']==sum(t['box_tokens']+t['source_tokens'] for t in c['by_group'].values())
 print(json.dumps([arm,'gate',gates]),file=out)
 for j,line in enumerate((d/'cost_rollouts.jsonl').open()):
  if j>=42*2048:break
  r=json.loads(line)
  assert r['step']==1+j//2048
  print(json.dumps([arm,*[r[k] for k in ('step','qid','Y','C','terminal','excluded')]]),file=out)
out.close()
