"""Check arithmetic and published aggregate consistency; private raw traces not shipped."""
import csv,json,math
from pathlib import Path
D=Path(__file__).resolve().parent
alias={'glm':'GLM-5.4','ds':'DeepSeek-v4.1-flash'}
for mode in ('strict','compat'):
 g=json.loads((D/f'gap_{mode}.json').read_text());c=json.loads((D/f'cer_{mode}.json').read_text())
 with (D/f'table_gap_{mode}.csv').open() as f:tab={r['model']:r for r in csv.DictReader(f)}
 assert set(g['models'])==set(c['models'])==set(g['paired']) and len(tab)==7
 assert g['panel_sha256']==c['panel_sha256']
 for m,z in g['models'].items():
  p=g['paired'][m];v=c['models'][m];r=tab[alias.get(m,m)]
  assert p['status']=='complete' and p['N']==30 and v['n']==38 and z['blur']['N']==z['miss']['N']==19
  assert sum(p['route_pairs'].values())==30 and (p['route_LR']-p['route_RL'])/30==p['CRS']
  assert p['CSR_positive']+p['CSR_negative']+p['CSR_tie']==p['both_crop']
  assert math.isclose(v['CER'],(z['blur']['CER']+z['miss']['CER'])/2,abs_tol=1e-12)
  for k,x in [('CER',v['CER']),('CER_blur',z['blur']['CER']),('CER_miss',z['miss']['CER']),('paired_CRS',p['CRS'])]:assert math.isclose(float(r[k]),x,abs_tol=1e-12)
  assert all(0<=z[s]['CER']<=1 for s in ('blur','miss'))
  assert (p['CSR'] is None)==(p['both_crop']==0)
print('7 models × 2 modes: aggregate CER/CRS, state and family denominators, CSV/JSON consistency passed')
