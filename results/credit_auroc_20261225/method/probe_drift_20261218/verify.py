from pathlib import Path
import numpy as np,json
r=Path('../../ideaspark_run/condition-continue-credit/signed_gold_8_20261218_v1/recovery16')
k=json.loads((r/'k8_compact16.json').read_text())
for i,t in enumerate(['SFT','A','B','SG16']):
    f=np.load('r%d.npz'%i)
    m=json.loads(str(f['meta']))
    assert f['h'].shape==(152,2,2560) and np.isfinite(f['h']).all()
    assert {x['uid'] for x in m}==set(k)
    assert len(set(x['prefix'] for x in m))==152
    assert 'frozen True' in Path(f'out{i}.log').read_text()
    assert all(x['tag']==t and len(x['counts'])==8 and min(x['counts'])>=0 and max(x['counts'])<=4 for x in m)
    if i>=2:
        name='B16' if i==2 else 'SG16'
        for x in m:
            v=k[x['uid']][name]
            assert np.mean([z[0] for z in v])==x['Y'] and sorted(z[1] for z in v)==sorted(x['counts'])
    print(t,len(m),sum(len(x['counts']) for x in m),np.mean([x['N'] for x in m]))
assert Path('exit_code').read_text().strip()=='0'
