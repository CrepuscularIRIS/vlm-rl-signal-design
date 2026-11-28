import pathlib,csv,json,hashlib,math
p=pathlib.Path(__file__).resolve().parent
for line in (p/'FILES.sha256').read_text().splitlines():
 sha,n=line.split('  ',1);assert hashlib.sha256((p/n).read_bytes()).hexdigest()==sha,n
D=[json.loads(l) for l in (p/'numeric_logs.jsonl').open()];I=list(csv.DictReader((p/'source_inventory.csv').open()));assert len(D)==len(I)==447; assert sum(bool(d['rows']) for d in D)==361; assert {d['source'] for d in D}=={r['source'] for r in I}
assert all(len(d['sha256'])==64 for d in D if 'sha256' in d)
with (p/'metrics_long.csv').open() as f:
 rows=list(csv.DictReader(f));assert len(rows)==299304;assert all(math.isfinite(float(r['value'])) for r in rows)
ex=json.loads((p/'dataset_and_eval_aggregates.json').read_text());assert sum(ex[0]['data']['by_source'].values())==13000;assert sum(ex[1]['data']['stats'][k]['trajectories'] for k in ['A','A_obs','B','C','mme'])==4000;assert [r['step'] for r in ex[-1]['data']]==list(range(1,52))
coord=[r for r in ex[5]['data'] if r['benchmark']!='micro'];n=sum(int(r['n']) for r in coord);assert n==8296
expected=[100*sum(int(r[k+'_correct']) for r in coord)/n for k in ('sft','grpo')]+[float(ex[4]['data'][0]['strict_accuracy_pct']),100*sum(int(r['coord_correct']) for r in coord)/n]
result=list(csv.DictReader((p/'full9_b5_endpoints.csv').open()));assert all(int(x['n'])==n and abs(float(x['strict_accuracy_pct'])-v)<1e-10 for x,v in zip(result,expected));print('PASS: file hashes, counts, finite numeric fields, 13K/SFT composition, Tree audit steps, B5 accuracy')
# 2026-11-28 B5 update: five matched model cells, explicit denominators and keyword totals.
b=json.loads((p/'b5_behavior.json').read_text());m={r['model']:r for r in b['metrics'] if r['benchmark']=='micro'};assert list(m)==['SFT','Standard GRPO','B4 v5','CoordFull','TreeOPO'];assert len(b['source_files'])==385;assert sum(q['rows'] for q in b['source_files'])==41480;assert [m[k]['correct'] for k in m]==[4069,4490,4441,4481,4354]
assert len(result)==5
for x in result:
 r=m[x['method']];n=r['n'];assert n==8296;assert abs(float(x['strict_accuracy_pct'])-100*r['correct']/n)<1e-10;assert abs(float(x['mean_crops'])-r['crop_total']/n)<1e-12
 assert sum(r.get('crop_'+str(i),0) for i in range(6))==n;assert sum(i*r.get('crop_'+str(i),0) for i in range(6))==r['crop_total'];assert sum(q['turns'] for q in b['keywords'] if q['model']==x['method'] and q['benchmark']=='micro')==r['turns']
 for word in ('locate','re_examine','fallback','commit','abstain','unparsed'):assert sum(q['turns'] for q in b['keywords'] if q['model']==x['method'] and q['benchmark']=='micro' and q['word']==word)==sum(q.get(word,0) for q in b['steps'] if q['model']==x['method'] and q['benchmark']=='micro')
for q in b['paired']:
 assert sum(q.get('outcome_'+x,0) for x in ('00','01','10','11'))==q['n'];assert sum(q.get('crop_'+x,0) for x in ('fewer','equal','more'))==q['n']
rec=json.loads((p/'recover_evidence.json').read_text());assert rec['legacy']['natural/all']['draws']==416;assert rec['legacy']['natural/all']['strict_delta']==.09375;assert rec['interventions']['sft']['miss']['support']['changed']==1;assert rec['interventions']['grpo']['miss']['support']['changed']==0
idx=list(csv.DictReader((p/'design_index.csv').open()));assert len(idx)==447;assert all(x['design_id'] and x['variant_alias'] for x in idx);assert {x['source'] for x in idx}=={x['source'] for x in I}
print('PASS: five B5 groups, exact denominators / paired totals / key-word totals, recovery readout, design labels')
# Outcome-selected CrossBench diagnostic, never an estimate of overall accuracy.
g=json.loads((p/'crossbench_gap.json').read_text())
assert g['full_b5_n']==8296 and g['single_image_n']==8158 and g['single_image_all5_wrong_n']==1937
assert sum(x['single_image_n'] for x in g['benchmarks'])==8158
assert sum(x['all5_wrong_n'] for x in g['benchmarks'])==1937
assert sum(x['selected_n'] for x in g['benchmarks'])==g['selected_n']==g['unique_original_image_sha256_n']==100
assert sum(g['operators'].values())==sum(g['tiers'].values())==100 and sum(g['answer_kind'].values())==100
assert g['primary_subset_n']==94 and g['count_arithmetic_subset_n']==59
for r in g['behavior']:
 assert r['n']==100 and r['strict_correct']==0
 assert sum(r['crop_'+str(i)] for i in range(6))==100
 assert abs(sum(i*r['crop_'+str(i)] for i in range(6))/100-r['mean_crops'])<1e-12
 assert r['end_answer']+r['end_non_answer']==100
 assert abs(r['full_b5_mean_crops']-m[r['model']]['crop_total']/m[r['model']]['n'])<1e-12
print('PASS: CrossBench selected counts, five strict-zero groups, crop and ending distributions')
# 2026-11-28: positive and negative behavior registry; outcome counts and actual B4 geometry proxy.
reg=json.loads((p/'b4_b1_registry.json').read_text());assert reg['single_image_n']==8158 and reg['crossbench']['n']==140 and reg['crossbench']['unique_image_sha256']==140
assert reg['crossbench']['hard']==100 and reg['crossbench']['contrast']==40 and reg['tree_original_sha_verified']==405
assert reg['task_registry']['unique_uid']==887
assert sum(reg['task_registry'][k] for k in ('all5_wrong','mixed','all5_correct'))==887
for x in reg['group_outcomes']:
 assert sum(x['correct_models_'+str(i)] for i in range(6))==x['n']
 assert sum(x[k] for k in ('all5_wrong','mixed','all5_correct'))==x['n']
for r in reg['model_behavior']:
 assert r['correct']+r['wrong']==r['n'] and r['cap_correct']+r['cap_wrong']==r['crop_cap']
 assert all(0<=r[k]<=r['n'] for k in ('re_examine','fallback','abstain','final_commit','near_repeat','exact_repeat','protocol_clean','nonanswer_end'))
for r in reg['tree_geometry']:
 assert r['local_proxy_n']+r['nonlocal_proxy_n']==r['n']
 assert r['local_correct']+r['local_wrong']==r['local_proxy_n'] and r['nonlocal_correct']+r['nonlocal_wrong']==r['nonlocal_proxy_n']
assert sum(x['total'] for x in reg['crossbench_by_benchmark'])==140 and sum(x['control'] for x in reg['crossbench_by_benchmark'])==40
print('PASS: B4/B1 registry denominators, correct/wrong controls, conditional geometry counts')
# Quick mixed B11 is a separate source snapshot, not formal B11.
q=json.loads((p/'quick_mixed_b11.json').read_text())
assert q['evaluation']=='quick_mixed_B11' and len(q['endpoints'])==4 and len(q['by_benchmark'])==36
assert [r['correct'] for r in q['endpoints']]==[4483,4424,4518,4376]
for x in q['endpoints']:
 assert x['n']==8296 and x['B5_reused']+x['B11_used']==8296 and x['B11_used']==x['B11_inherited']+x['B11_new']
 a=[r for r in q['by_benchmark'] if r['model']==x['model']]
 assert len(a)==9 and sum(r['n'] for r in a)==8296 and sum(r['correct'] for r in a)==x['correct']
 assert abs(100*x['correct']/8296-float(x['micro_pct']))<=.00500001
 assert abs(100*sum(r['correct']/r['n'] for r in a)/9-float(x['macro_pct']))<=.00500001
 assert abs(x['hybrid_mean_crops']-float(x['mean_crops_reported']))<=.00500001
from collections import defaultdict
qd=defaultdict(list)
for r in csv.DictReader((p/'quick_mixed_b11_crop_distribution.csv').open()):
 qd[r['display_model'],r['benchmark'],r['measure']].append(r)
assert len(qd)==120
for (model,bench,measure),a in qd.items():
 assert sum(int(r['count']) for r in a)==int(a[0]['n'])
 assert abs(sum(float(r['share']) for r in a)-1)<1e-9
 if bench=='micro' and measure=='hybrid':
  row=next(x for x in q['endpoints'] if x['model']==model)
  assert abs(sum(int(r['crops'])*int(r['count']) for r in a)/8296-row['hybrid_mean_crops'])<1e-10
print('PASS: quick mixed B11 source, accuracy and crop counts; formal result separate')
