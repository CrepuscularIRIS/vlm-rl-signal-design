import gzip,hashlib,json,glob,os
from pathlib import Path
C=Path('../../ideaspark_run')
p={r['uid']:r for r in map(json.loads,(C/'verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl').open())}
pre=json.load(open('prefixes.json'))
need=[]
for u,r in pre.items():
 path=p[u]['exact_path'] or 'DATA_ROOT/icml/latest_auc_20261225/images'+r['path']
 if Path(path).is_file():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==r['sha']
 else:need.append(r['path'])
 r['path']=path
print(len(need),len(pre))
if need:
 Path('more.list').write_text('\n'.join(need)+'\n')
else:json.dump(pre,open('bases.json','w'))
