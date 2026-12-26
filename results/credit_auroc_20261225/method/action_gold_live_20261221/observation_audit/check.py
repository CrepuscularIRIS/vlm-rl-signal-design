from pathlib import Path
import json,hashlib
from collections import Counter
E=Path('evidence/formal_v1_grpo')
data=[]
for tag,starts in [('action_gold_b0_q4b_20261221_v1',[0,8]),('sc_ab_20261204T164351Z_B',[0,16])]:
 e=E/tag
 print(tag)
 for i in starts:
  env=dict(l.strip().split('=',1) for l in open(e/f'launch_{i}.env') if '=' in l)
  c=Path(env['CAPTION_GRPO_CODE'])
  print(i, {k:env.get(k) for k in ('CAPTION_MAX_CROPS','MASK_TRUNCATED','POOL','CAPTION_NATIVE_TOOL','CAPTION_EXPECT_TEMPERATURE','CAPTION_EXCLUDE_GROUP_STATS')})
  for p in ['caption_env.py','../present.py','../crop_geometry.py','../ref/caption_v51.py']:
   print(p,hashlib.sha256((c/p).read_bytes()).hexdigest())
  print([line.strip() for line in open(c/'easyr1_caption.py') if 'TURN_MAX_TOKENS =' in line or 'sampling.max_tokens =' in line])
 with open(e/'cost_rollouts.jsonl') as f:
  rows=[json.loads(next(f)) for _ in range(2048)]
 data.append(Counter(json.dumps([r[k] for k in ('qid','terminal','Y','C','delivered_boxes','policy_tokens')]) for r in rows))
print('step1 common rows',sum((data[0]&data[1]).values()))
gates=[json.loads(l) for l in (E/'action_gold_b0_q4b_20261221_v1/stage_gate.jsonl').open()]
print('last gate',gates[-1]['step'])
