"""Recompute the public 7-step snapshot using ratios of sums."""
import csv
from pathlib import Path

file = Path(__file__).parent / 'evidence/steps_01_07.csv'
with file.open() as f:
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
assert [r['step'] for r in rows] == list(range(1, 8))
for r in rows:
    assert r['planned'] == r['active'] + r['rounded_front']
    assert r['active_success'] + r['active_failure'] == r['active']
    assert r['remote'] <= r['active'] <= r['supported'] <= r['positive_value'] <= r['selected'] <= r['eligible']
    assert 0 < r['front'] <= .25 * r['mass']
t = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'step'}
for k, v in t.items():
    print(k, round(v, 8))
for num, den in [('front', 'mass'), ('front_seq', 'mass_seq'), ('front_seq', 'positive_base_seq'),
                 ('front_seq', 'base_seq'), ('history_critical_seconds', 'step_seconds')]:
    print(f'{num}/{den} = {100*t[num]/t[den]:.5f}%')
