"""Run the published trajectory with the exact training arguments."""
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from positive_evidence import allocate

root = Path(__file__).resolve().parent
cfg = json.loads((root / 'launch.json').read_text())
for name, digest in cfg['code_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
assert not cfg['B0'] and not cfg['normalize']
gold = [0.47594432988345864, 0.5138530142158394, 0.8756692907694651, 0.940076092137578]
lengths = [51, 45, 58]
a = allocate(gold, lengths, rho=cfg['rho'], beta=cfg['beta'], normalize=cfg['normalize'])
for t, n in enumerate(lengths):
    expected = a.gain[t] * (1 if t == 0 else .75)
    if t + 1 < len(lengths):
        expected += .25 * a.gain[t+1]
    assert isclose(a.per_token_d[t] * n, expected)
    print(t+1, f'{a.delayed[t]:.5f}', f'{a.per_token_d[t]:.6f}')
assert isclose(sum(a.delayed), sum(a.gain))
assert round(sum(a.delayed), 5) == .46413
for record in json.loads((root / 'replay.json').read_text()).values():
    assert record['h_rows'] == record['transfer_paths'] + record['first_only']
    assert record['steps'] == 51 and record['rows'] == 12992*8
    assert abs(record['mass'] - record['target_mass']) < .001
with (root / 'comparison_auc.csv').open(newline='') as f:
    table = list(csv.DictReader(f))
assert len(table) == 70
for scope, target, old, new in [
    ('F4_success','late_only',.567,.612),
    ('actor_free','help',.476,.524),
    ('sft_free','help',.523,.522),
]:
    scores = {r['score']: r for r in table if r['scope']==scope and r['target']==target}
    assert round(float(scores['fixed']['auc']),3) == old
    assert round(float(scores['positive']['auc']),3) == new
    assert float(scores['positive']['dlo']) < 0 < float(scores['positive']['dhi'])
print('OK')
