import json,hashlib
from pathlib import Path
base=Path('receipts')
assert (base/'run.exit').read_text().strip()=='0'
st=json.loads((base/'stats.json').read_text())
audit=st['audit'];print(audit)
assert st['sg9']['questions']==105 and st['sg10_16']['questions']==682
assert not audit['root_nonzero'] and audit['check_rows'] and audit['max_error']<1e-4
for line in (base/'frozen.sha256').read_text().splitlines():
    key,name=line.split(maxsplit=1)
    if name.startswith('panel'):continue
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==key,name
for r in range(4):
    msg=(base/f'gpu{r}.log').read_text().splitlines()[-1]
    assert msg.startswith('DONE ') and int(msg.split()[1])==len((base/f'out{r}.jsonl').read_text().splitlines())
    print(msg)
def rows(p):return {x['index']:x for x in map(json.loads,p.open())}
a=rows(Path('preview/sg9.jsonl'))
b={k:v for r in range(4) for k,v in rows(base/f'out{r}.jsonl').items() if v['step']==9}
assert a==b
print('preview and final SG9 match')
