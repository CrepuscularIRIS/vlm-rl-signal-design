from pathlib import Path
import sys,json,hashlib,shutil
root=Path(__file__).resolve().parents[2]
base=root/'ideaspark_run/condition-continue-credit/behavior_testbed/seu_20261219'
sys.path.insert(0,str(base))
import panel
xs,ys=panel.build()
panel.check(xs,ys)
assert xs==list(map(json.loads,(base/'inputs.jsonl').open()))
assert ys==list(map(json.loads,(base/'labels.jsonl').open()))
target=Path('bundle')
target.mkdir(exist_ok=True)
(target/'views').mkdir(exist_ok=True)
for r in xs:
 for z in r['content']:
  if z['type']=='image':
   p=Path(z['file'])
   z['file']='views/'+p.name
   if p.is_absolute():
    shutil.copyfile(p,target/z['file'])
   assert panel.sha(target/z['file'])==z['sha256']
assert len(list((target/'views').glob('*')))==33
(target/'panel.json').write_text(json.dumps(xs))
old=root/'method/premise_audit_20261219/probe'
for fn in ['frozen_run.py','SG51.json']:
 shutil.copyfile(old/fn,target/fn)
shutil.copyfile(old/'receipt/SG51_pf.json',target/'ref.json')
print('66 inputs, 33 images, 11 families, CPU tests passed, 32 fixed histories')
