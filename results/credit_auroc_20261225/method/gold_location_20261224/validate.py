from pathlib import Path
import pandas as pd,numpy as np,re
for f in Path().glob('*.md'):
 for t in re.findall(r'\]\(([^)]+)\)',f.read_text()):
    if not t.startswith('https'):assert Path(t.split('#')[0]).exists(),t
s=pd.read_csv('shuffle.csv');a=pd.read_csv('auroc.csv');c=pd.read_csv('controls_auc.csv')
for r in s.itertuples():
    k=['failure','success'][r.y]
    t=c if r.target=='big' else a
    if r.target=='big':k+='_threshold_0.125'
    assert np.isclose(r.auc,t[(t.scope==k)&(t.score==r.score)&(t.target==r.target)&(t['match']=='all')].auc.item())
d=pd.read_csv('labels.csv');assert len(d)==200 and sum(d.L!=0)==173
assert len(d[d.y==1])==128 and len(d[d.y==0])==72
for y,z in [(1,[15,14,14]),(0,[25,25,19])]:
 assert [sum(d[m+'_pick']&(d.y==y)&(d.L*(2*y-1)<0)) for m in ['gate','pos','s']]==z
print('links, controls and selection totals verified')
