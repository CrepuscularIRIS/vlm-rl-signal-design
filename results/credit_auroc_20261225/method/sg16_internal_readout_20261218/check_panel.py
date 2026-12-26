import json,numpy as np,glob
from pathlib import Path
b=Path('../../ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/recovery16')
raw=json.loads((b/'k8_compact16.json').read_text())
ms=[m for i in range(4) for m in json.loads(str(np.load(f'r{i}.npz')['meta']))]
for m in ms:
    if m['step']!=0:continue
    d=raw[m['uid']]['SG16']
    assert sum(x[0] for x in d)/8==m['Y']
    assert sum(x[1] for x in d)/8==m['N']
    assert sum(x[1]==0 and x[2]=='answer' for x in d)/8==m['S']
assert {m['uid'] for m in ms if m['step']==0}==set(raw)
print('Matched',len(raw),'SG16 panel rows')
