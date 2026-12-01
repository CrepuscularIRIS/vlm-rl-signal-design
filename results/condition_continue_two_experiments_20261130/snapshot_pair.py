from pathlib import Path
import json,collections,datetime,hashlib
tag='paired_continue_gate8_20261201T022834Z'
d=Path('evidence/formal_v1_grpo')/tag
o=Path('outputs')/('grpo_fv1_'+tag)
def read_lines(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
credit=read_lines(d/'live_credit.jsonl')
f=credit[0]['funnel'];assert f['mixed_groups']+f['pure_or_empty']==f['groups']
assert f['candidate']==f['dual_valid']+f['invalid_terminal']+f['missing_second_view']
assert f['eligible']==f['dual_valid']-f['near_same_window']==f['natural_only_win']+f['auxiliary_only_win']+f['tied']
tim=[];tc=collections.Counter()
for p in sorted(d.glob('paired_timing_rank*.jsonl')):
 rows=read_lines(p)[:4];assert len(rows)==4
 tc.update({})
 for r in rows:tc.update(r['counts'])
 tim.append({'rank':int(p.stem[-1]),'seconds':sum(r['seconds'] for r in rows),'requests':sum(r['requests'] for r in rows)})
assert tc['candidate']==f['candidate'] and sum(x['requests'] for x in tim)<=f['candidate']
g=read_lines(d/'stage_gate.jsonl')
gates=[{k:v for k,v in x.items() if k in ('step','world','timing','actor','credit','elapsed_s','stop')} for x in g]
a=[x for x in sorted(d.glob('audit_step*.json'))]
updates=read_lines(o/'updates.jsonl')
roll=collections.defaultdict(collections.Counter)
for x in read_lines(o/'rollouts.jsonl'):
 c=roll[x['step']];c.update(n=1,correct=x['correct'],crops=x['crops'],gen_tokens=x['gen_tokens'],excluded=int(x['excluded']))
rollup={str(k):dict(v) for k,v in roll.items()}
source={'credit_rows_01.jsonl':sha(d/'credit_rows_01.jsonl'),'first_batch_credit_record_sha256':hashlib.sha256(json.dumps(credit[0],sort_keys=True,separators=(',',':')).encode()).hexdigest()}
result=dict(snapshot_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),tag=tag,training_status='running_at_snapshot' if not (d/'exit_code').exists() else 'exited',completed_gate_steps=[x['step'] for x in g],completed_gate_count=len(g),audit_files=[p.name for p in a],available_credit_calls=[x['step'] for x in credit],first_batch_credit=f,first_batch_aux_timing=tim,first_batch_aux_totals=dict(tc),ledger_rollup=rollup,optimizer_gate=gates,exit_code=int((d/'exit_code').read_text()) if (d/'exit_code').exists() else None,source_sha256=source,stop_step=8,schedule_steps=51,formal_B11='not run / no result')
print(json.dumps(result,ensure_ascii=False))
