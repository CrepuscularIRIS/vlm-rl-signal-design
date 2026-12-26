import json,hashlib,collections
from pathlib import Path
base=next(Path('../hybrid_k0_eval_20261220/raw').glob('*/cases.jsonl'))
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(base.read_bytes())=='dcfca1b4906b122c891ccf9844bd0747cc40047978909b1c52340b38703d0340'
z=list(map(json.loads,base.open()));assert len(z)==8296
panel=[];count=collections.Counter()
for n in sorted(set(r['benchmark'] for r in z)):
 t=[r for r in z if r['benchmark']==n and not r['sft_image_exact']]
 print(n,len(t),collections.Counter(len(r['images']) for r in t))
 for r in sorted(t,key=lambda r:sha(('sft-only-v51-20261225/'+r['uid']).encode())):
    if count[n]>=48:break
    panel.append(r);count[n]+=1
assert len(panel)==432
Path('nine.json').write_text(json.dumps(panel,ensure_ascii=False))
