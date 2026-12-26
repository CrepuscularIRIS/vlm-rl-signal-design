import json,hashlib
from pathlib import Path
C=Path('../../ideaspark_run')
p={r['uid']:r for r in map(json.loads,(C/'verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl').open())}
a=json.load(open('cf_inputs.json'))
for r in a:
 s=p[r['uid']];r['path']=s['exact_path'] or 'DATA_ROOT/icml/latest_auc_20261225/images'+r['path']
 assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['fam']
Path('union_inputs.json').write_text(json.dumps(a))
