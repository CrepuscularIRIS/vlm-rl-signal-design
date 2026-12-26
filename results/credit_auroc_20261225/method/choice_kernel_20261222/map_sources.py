import json,glob,hashlib,os,collections
from pathlib import Path
L=Path('DATA_ROOT/icml/choice_kernel_20261222')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
d={g['uid']:g for g in map(json.loads,open('../../ideaspark_run/verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl'))}
allg=[g for f in (L/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open())]
index=collections.defaultdict(list)
for root in ['DATA_ROOT/icml/corpus_v2_13k','DATA_ROOT/icml/premise_audit_20261219',str(L/'sources')]:
 for path,dirs,files in os.walk(root):
  for name in files:index[name].append(Path(path)/name)
paths={};missing=[]
for g in allg:
 a=d[g['q']]
 assert a['source_sha256']==g['fam']
 for p in [a['exact_path'],a['local_original_path'],*index[Path(g['path']).name],*index[g['fam']]]:
  if p and Path(p).is_file() and sha(p)==g['fam']:
    paths[g['fam']]=str(p);break
 else:
  assert g['path'].startswith('SCRATCH_ROOT/datasets/rl_src_20261112/') and '..' not in g['path']
  missing.append(g['path'][1:])
(L/'sources.json').write_text(json.dumps(paths))
(L/'missing.txt').write_text(''.join(v+'\n' for v in sorted(set(missing))))
print(len(allg),len(paths),len(set(missing)))
