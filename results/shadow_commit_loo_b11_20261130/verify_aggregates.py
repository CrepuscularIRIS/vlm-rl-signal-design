"""Validate the public aggregate-only archive without private trajectories."""
from pathlib import Path
import csv,hashlib,json,math
D=Path(__file__).resolve().parent
a=json.loads((D/'formal_b11_summary.json').read_text())
b=a['benchmarks']; m=a['micro']; models=list(a['macro'])
assert len(b)==9 and sum(x['n'] for x in b.values())==m['n']==8296
assert a['task_count']==77 and len(a['verification']['candidate_task_hashes'])==77
assert sum(x['rows'] for x in a['verification']['candidate_task_hashes'].values())==8296
for model in models:
    assert sum(x[model]['correct'] for x in b.values())==m[model]['correct']
    assert math.isclose(m[model]['accuracy'],m[model]['correct']/8296)
    assert math.isclose(a['macro'][model],sum(x[model]['accuracy'] for x in b.values())/9)
    for x in [*b.values(),m]:
        s=x[model]; hist=s['crop_histogram']
        assert sum(hist.values())==x['n'] and math.isclose(sum(int(c)*n for c,n in hist.items())/x['n'],s['mean_crops'])
for x in [*b.values(),m]:
    for k,p in x.items():
        if k.endswith('_to_ShadowCommit'):
            base=k.removesuffix('_to_ShadowCommit')
            assert p['wrong_to_right']-p['right_to_wrong']==x['ShadowCommit']['correct']-x[base]['correct']
t=json.loads((D/'training_aggregate.json').read_text()); rows=t['rows']
assert t['exit_code']==0 and [r['step'] for r in rows]==list(range(1,52))
assert sum(r['n'] for r in rows)==103936 and sum(r['groups'] for r in rows)==12992
assert all(r['probe_loss_tokens']==r['environment_loss_tokens']==0 and len(r['actor'])==4 and all(x['frozen_unchanged'] and x['grad_finite'] for x in r['actor']) for r in rows)
assert len(list(csv.DictReader((D/'training_steps.csv').open())))==51
assert len(list(csv.DictReader((D/'formal_b11_by_benchmark.csv').open())))==121
assert len(list(csv.DictReader((D/'formal_b11_pairs.csv').open())))==60
for name in ('shadow_credit.py','shadow_probe.py'):
    assert hashlib.sha256((D/name).read_bytes()).hexdigest()==t['runtime_source_sha256'][name]
print('PASS: 51 steps, 8296 B11 UID aggregate, all 11 models, crop histograms, pair counts and runtime code hashes')
