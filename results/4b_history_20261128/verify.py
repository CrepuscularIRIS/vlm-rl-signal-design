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
