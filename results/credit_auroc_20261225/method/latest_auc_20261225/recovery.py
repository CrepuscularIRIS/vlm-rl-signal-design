"""Post-hoc readout diagnostics only. No new fitting or reward."""
import csv,json
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
data={r['key']:r for r in map(json.loads,(p/'scores.jsonl').open())}
rows=[]
for r in data.values():
 o=r['actual'];g=[n for n,y in o if y];a={n for n in g if n>0};b={n for n,y in o if n>0 and not y}
 assert len(o)==8 and len(r['forced'])==4
 rows.append(dict(model=r['model'],key=r['key'],family=r['family'],f4=str(sum(r['forced'])),anyC=str(int(bool(a))),exact_n_opposite=str(int(bool(a&b))),EA=str(int(len(set(g))>1))))
def compare(sel, label, target):
    a=[data[r['key']] for r in sel]
    y=np.array([target(r) for r in sel],bool)
    n=len(sel)
    assert len(set(r['family'] for r in sel))==n
    counts=np.random.default_rng(20261218).multinomial(n,[1/n]*n,10000)
    counts=np.vstack([np.ones(n),counts])
    den=counts[:,y].sum(1)*counts[:,~y].sum(1)
    assert den.min()>0
    def auc(x):
        diff=x[y,None]-x[None,~y]
        return (((diff>0)+.5*(diff==0))@counts[:,~y].T*counts[:,y].T).sum(0)/den
    def fmt(x):
        return '%.3f [%.3f,%.3f]'%(x[0],*np.quantile(x[1:],[.025,.975]))
    print(label,n,y.sum(),*[k+' '+fmt(auc(np.array([v(r) for r in a]))) for k,v in
        [('R',lambda r:r['R']),('-G',lambda r:-r['gold']),('risk',lambda r:r['risk'])]])
for model in ['B','A','SFT']:
    sub=[r for r in rows if r['model']==model]
    hard=[r for r in sub if r['f4']=='0']
    equal=lambda r:r['exact_n_opposite']=='1'
    compare(sub,model+' F4=0',lambda r:r['f4']=='0')
    compare(sub,model+' equal_N',equal)
    compare(hard,model+' hard_equal_N',equal)
    compare(hard,model+' hard_anyC',lambda r:r['anyC']=='1')
    print('equal_N with EA=0',sum(equal(r) and r['EA']=='0' for r in hard))
