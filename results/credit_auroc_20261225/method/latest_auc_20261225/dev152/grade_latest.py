from project import *
import aggregate
base=E
aggregate.D=out
aggregate.anchors=panel
for f in ['bank.json','actions.json','panel.jsonl']:
 (out/f).write_bytes((base/f).read_bytes())
bank=json.loads((out/'bank.json').read_text())
assert set(bank)=={p.stem for p in (out/'reads').glob('*.json')}
g=aggregate.grades()
assert len(g)==4527
(out/'grades.json').write_text(json.dumps(g,ensure_ascii=False))
old=json.load(open(base/'grades.json'))
for k in [False,True]:
 pairs=[(v['y'],z['y']) for h,b in bank.items() if bool(b['action'])==k for v,z in zip(old[h],g[h],strict=True)]
 print('changed view',k,'labels',len(pairs),'flips',sum(a!=b for a,b in pairs))
