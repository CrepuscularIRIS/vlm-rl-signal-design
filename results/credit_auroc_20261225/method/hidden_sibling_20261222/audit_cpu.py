from pathlib import Path
from collections import Counter
import hashlib,json,os
p=Path(os.environ['p'])
a=Path('../sg_update_probe_20261218')
r=(a/'verify_weights.log').read_text().splitlines()
assert r[-1]=='tensor validation passed'
ref=dict()
for row in (a/'inputs.sha256').read_text().splitlines():
  h,name=row.split(maxsplit=1)
  if 'train_trace' in name:
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    ref[name]=h
assert len(ref)==4
source=(p/'evidence/formal_v1_grpo/signed_gold_q4b_20261218_v1/train.log')
with open(source,errors='replace') as f:
    sampling=next(l[l.index('Sampling params:'):].strip() for l in f if 'Sampling params:' in l)
suffix1=Counter();suffix2=Counter();count=Counter();mark=Counter();files={}
for name in sorted(Path('.').glob('panel?.jsonl')):
    for g in map(json.loads,name.open()):
        for x in g['rows']:
            suffix1[tuple(x['req'][-3:])]+=1
            suffix2[tuple(x['rec'][-3:])]+=1
            count[g['step']]+=1
            if 151655 in [x['req'][k] for k in (x['c']+x['b'])]:mark['image_marker']+=1
for f in ('tokenizer.json','chat_template.jinja','preprocessor_config.json'):
    sha=hashlib.sha256((Path(os.environ['model'])/f).read_bytes()).hexdigest()
    sft=hashlib.sha256((p/'outputs/sft_fv2beh4kch_q3vl4b'/f).read_bytes()).hexdigest()
    files[f]=dict(checkpoint=sha,sft=sft,same=sha==sft)
summary=dict(verified_inputs=ref,historical_verification=r[-2:],sampling=sampling,fields=files,counts=count,request_suffix=str(suffix1),receipt_suffix=str(suffix2),marker_in_action=mark)
print(json.dumps(summary,indent=2))
