from pathlib import Path
import sys,json,runpy
root=Path(__file__).resolve().parent
a=root/'action_gold_b0_20261221_v1'
b=root/'sg_hybrid_k0_uncentered_20261220_v1'
p=root.parents[1]/'ideaspark_run/condition-continue-credit'/a.name
def load(path): return json.loads(path.read_text())
assert (a/'state').read_text().strip()=='complete_8_B11'
assert all((a/f).read_text().strip()=='0' for f in ('train8.exit','subset_ActionStep8.exit','sequence.exit'))
assert load(a/'check8.json')['verified']
stages=[json.loads(l) for l in next(root.glob('formal_v1_grpo/*/stage_gate.jsonl')).read_text().splitlines()]
assert [s['step'] for s in stages]==list(range(1,9))
for s in stages:
 g=s['gf']
 assert not s['early_stop'] and s['stop']==(s['step']==8)
 assert len(s['actor'])==4 and all(z['grad_finite'] and z['frozen_unchanged'] and (z['parameter_delta']>0)==(s['step']>1) for z in s['actor'])
 assert g['placement']=='bbox_source' and g['rho']==g['transfers']==0
 assert g['h_tokens']==sum(z['box_tokens']+z['source_tokens'] for z in g['by_group'].values())
sys.argv=['paired.py','8']
compare=runpy.run_path(str(p/'paired.py'))['compare']
x=compare(load(p/'panel.json'),load(b/'UncenteredStep8_B11.json'),load(a/'ActionStep8_B11.json'))
x['method']=x['method'].replace('K0Base8','UncenteredStep8')
assert x['micro']['experiment_totals']==load(a/'gate8.json')['experiment']
assert x['micro']['reference_totals']==load(b/'gate8.json')['experiment']
(root/'vs_uncentered.json').write_text(json.dumps(x,indent=2))
print(x['micro'],x['macro'])
