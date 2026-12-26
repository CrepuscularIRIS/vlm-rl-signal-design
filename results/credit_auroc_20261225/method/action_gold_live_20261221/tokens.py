from pathlib import Path
import gzip,json,sys
out=gzip.open(sys.stdout.buffer,'wt')
for name,f in [('A','action_gold_b0_q4b_20261221_v1'),('B0','sc_ab_20261204T164351Z_B')]:
 p=Path('grpo_fv1_'+f)/'rollouts.jsonl'
 if not p.is_file():continue
 for line in p.open():
  r=json.loads(line)
  if r['step']>42:break
  if r['terminal']=='length' or r['step']>=33:
   print(json.dumps([name]+[r[k] for k in ('step','qid','correct','crops','terminal','gen_tokens','policy_tokens','excluded')]+[int('turns' in r)]),file=out)
out.close()
