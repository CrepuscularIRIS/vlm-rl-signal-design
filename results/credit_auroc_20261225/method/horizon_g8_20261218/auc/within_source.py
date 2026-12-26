"""Post hoc check: only compare positive-negative examples from the same corpus."""
import csv,json
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
data=list(csv.DictReader((here/'scores.csv').open()))
ref=json.loads((here/'auc.json').read_text())
rows=[]
for key in ['tool_free','invalid_as_zero','mean_gt2','natural']:
    def included(x):
        if key=='tool_free' and x['complete']!='True':return -1
        if key=='mean_gt2':return int(float(x['mean_crops'])>2)
        k=int(x['k_short' if key=='natural' else 'k_correct'])
        return 1 if k==0 else (0 if k>=4 else -1)
    pos=[x for x in data if included(x)==1];neg=[x for x in data if included(x)==0]
    def matrix(field):
        return .5+.5*np.sign(np.array([float(x[field]) for x in pos])[:,None]-np.array([float(x[field]) for x in neg]))
    A=matrix('H8');B=matrix('behavior')
    expected=ref[key] if key=='mean_gt2' else ref[key]['4']
    assert np.isclose(expected['auc']['H8'][0],A.mean()) and np.isclose(expected['auc']['behavior'][0],B.mean())
    agg=[]
    for name in ('zwz2','mme','vp'):
        ix=[i for i,v in enumerate(pos) if v['uid'].split(':')[1]==name]
        jx=[i for i,v in enumerate(neg) if v['uid'].split(':')[1]==name]
        u=A[np.ix_(ix,jx)];v=B[np.ix_(ix,jx)]
        if u.size:agg.append((u,v))
        rows.append([key,name,len(ix),len(jx),u.size,u.mean() if u.size else None,v.mean() if u.size else None])
    rows.append([key,'pooled_within',len(pos),len(neg),sum(len(u.ravel()) for u,v in agg),*[np.concatenate([z[i].ravel() for z in agg]).mean() for i in (0,1)]])
with (here/'within.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['task','source','positive','negative','comparisons','H8','behavior']);w.writerows(rows)
