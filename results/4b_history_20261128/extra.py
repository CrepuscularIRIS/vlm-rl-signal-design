import pathlib,json,hashlib,csv,io,sys
R=pathlib.Path(sys.argv[1]).resolve()
P=R/'myproject'
files=[R/'datasets/rl_pool_v2_c5_20261112/MANIFEST_train.json',R/'datasets/sft_fv2beh4k_cropheavy_20261117/BUILD.json',R/'datasets/rl_pool_v51_13k_c5_20261112/MANIFEST_train.json',P/'evidence/eval_fv2beh4kch_full_equal_b5_20261118/summary.csv',P/'evidence/B4-v5-step51-full9-B5-20261123/summary.csv',P/'evidence/eval_b4_coord_typed_geometry_full_b5_20261126/summary.csv',P/'evidence/eval_b4_v4_step24_hard_b5_20261121/summary.csv',P/'evidence/temporal_structural_credit_train_20261127/audit/milestone_051/summary.json',P/'evidence/temporal_structural_credit_train_20261127/audit/milestone_051/steps.json']
for f in files:
 raw=f.read_bytes();d=json.loads(raw) if f.suffix=='.json' else list(csv.DictReader(io.StringIO(raw.decode())))
 if 'MANIFEST_train' in f.name:
  d={k:v for k,v in d.items() if k in ['rows','source_rows','by_source','by_group','images','crop_budget','shuffle_seed','sha256','selection_sha256','flags_sha256','keep_sft_image_rows']}
 elif f.name=='BUILD.json':d={k:v for k,v in d.items() if k in ['seed','sampling_policy','trajectories','turnwise_rows','distinct_originals','stats']}
 elif f.suffix=='.csv':
  # summary-only fields, not item-level or source machine paths
  d=[{k:v for k,v in r.items() if k!='provenance' and k!='terminal_json'} for r in d]
 print(json.dumps(dict(source=str(f.relative_to(R)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),data=d),separators=(',',':')))
