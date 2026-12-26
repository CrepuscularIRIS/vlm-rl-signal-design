from analyze import *
from itertools import chain
from sklearn.metrics import roc_auc_score
rows={r['i']:r for r in map(json.loads,gzip.open('B.jsonl.gz')) if r['never']}
d=pd.DataFrame([dict(**x,**geom(rows[x['i']])) for x in chain.from_iterable(map(json.loads,open(f)) for f in ('B.jsonl','B.first.jsonl')) if x['i'] in rows])
assert d.i.is_unique and len(d)==len(rows)==156 and d.touch.sum()==46
d['delta']=d.post-d.pre
print('never',d.sha.nunique(),d.touch.sum(),d['shift'].sum())
print(pd.DataFrame({l:{s:roc_auc_score(d[l],d[s]) for s in ['box','cap','full','pre','delta','box_real','full_real','scale']} for l in ['touch','shift','cov90','y']}).round(3))
