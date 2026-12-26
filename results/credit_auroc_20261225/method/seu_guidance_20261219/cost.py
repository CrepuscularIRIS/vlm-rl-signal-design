"""Workload scenarios, no throughput assumption."""
import json,statistics
from pathlib import Path
d=Path('../../ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/receipts/training')
rows=list(map(json.loads,(d/'cost_steps.jsonl').open()))
s=list(map(json.loads,(d/'stage_gate.jsonl').open()))
assert len(rows)==len(s)==8 and all(r['groups']==256 for r in rows)
cuts=statistics.mean(r['mean_crops']*2048 for r in rows)
print('SG8 historical calls/step',cuts,'step seconds',statistics.mean(r['timing']['step'] for r in s))
for n in [128,512,2048,cuts]:
 print('guided positions',n,'added prompt tokens',20*n,'extra samples for online pair x4',8*n)
print('offline extra answers for 256 histories (paired x4)',256*2*4)
config=json.load(open('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/config.json'))['text_config']
dim=config['hidden_size']; layers=config['num_hidden_layers']
print('4B',dim,layers,'BF16 last-token vector MiB per 2048 rows',dim*2*2048/2**20,'all decoder blocks',dim*layers*2*2048/2**20)
print('per GPU MiB per 512 rows',dim*layers*2*512/2**20)
