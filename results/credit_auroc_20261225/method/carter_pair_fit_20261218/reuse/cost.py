"""Only reads SG8 native receipts. Dense costs are analytical scenarios, not latency measurements."""
from pathlib import Path
from statistics import mean
import json
p=Path(__file__).resolve().parents[3]/'ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/receipts/training'
def read(stem):
    return list(map(json.loads,(p/(stem+'.jsonl')).read_text().splitlines()))
s=read('stage_gate')
ranks=[read(f'gold_rank{r}') for r in range(4)]
assert len(s)==8 and all(len(r)==4*len(s) for r in ranks)
flat=sum(ranks,[])
def total(k):
    return sum(r.get(k,0) for r in flat)
assert all(r['reader']=='rollout' and not r['swapped'] for r in flat)
print('SG8: means over 8 steps')
step=mean(t['timing']['step'] for t in s)
old=mean(t['timing']['old'] for t in s)
critical=mean(t['estimated_gold_critical_s'] for t in s)
max_rank=mean(max(t['gold_seconds_by_rank']) for t in s)
critical_body=0
for i,t in enumerate(s):
    batches=list(zip(*(r[i*4:i*4+4] for r in ranks)))
    slow=[max(b,key=lambda r:r['elapsed_s']) for b in batches]
    assert abs(sum(r['elapsed_s'] for r in slow)-t['estimated_gold_critical_s']) < 1e-5
    critical_body+=sum(b.get('body_seconds',0) for b in slow)
for k in ['logical','physical','saved','mc','short','input_tokens','cached_tokens','mc_fallback']:
    print(k,total(k)/len(s))
print('cached tokens / total input tokens incl. HF',total('cached_tokens')/total('input_tokens'))
print('short fraction',total('short')/total('physical'), 'short share of summed worker times', total('body_seconds')/total('elapsed_s'))
print('step_s',step,'old_s',old,'max_rank_sum_s',max_rank,'sum_chunk_max_s',critical,'share',critical/step)
print('short seconds on slowest workers by chunk',critical_body/len(s),'other seconds',critical-critical_body/len(s))
print('ratio vs old: extra cost break even when replacing gold',critical/old)
for L in [2048,4096,8192]:
    n=36*32*L*L
    copied=n*4/2**30
    print('L',L,'bf16 full GiB',n*2/2**30,'fp32 copy GiB',copied,'one layer 128 query rows fp32 MiB',32*128*L*4/2**20)
    if L==4096:
        print('hypothetical D2H bandwidth GiB/s per GPU to fit 6402 FP32 copies in 198s',copied*6402/4/198)
        print('one 128-token turn vs full rows',L/128,'x fewer')
print('per turn summary fp32 KiB',36*32*4*4/1024)
