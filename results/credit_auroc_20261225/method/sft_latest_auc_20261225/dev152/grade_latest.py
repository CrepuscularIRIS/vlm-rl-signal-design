from project import *
import aggregate
base=E
aggregate.D=out
aggregate.anchors=panel
bank=json.loads((out/'bank.json').read_text())
assert set(bank)=={p.stem for p in (out/'reads').glob('*.json')}
g=aggregate.grades()
assert len(g)==len(bank)
(out/'grades.json').write_text(json.dumps(g,ensure_ascii=False))
