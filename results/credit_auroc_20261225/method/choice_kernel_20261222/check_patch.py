from pathlib import Path
import numpy as np,json
base=Path('receipts')
for i in [0,1]:
    name=f'data{i}.jsonl'
    a,b=[json.loads(next(f.open())) for f in [base/'native'/name,base/name]]
    assert a['index']==b['index'] and a['length']==b['length']
    print(i,a['sec'],b['sec'])
    for key in ['avg_lp','request','raw']:
        v=np.array(a[key])
        r=np.max(abs(v-b[key]))/np.max(abs(v))
        print(key,r)
