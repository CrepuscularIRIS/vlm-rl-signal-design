import pandas as pd, json, gzip, numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
d=pd.DataFrame((json.loads(l) for l in gzip.open(base/'records.gz')),columns='arm s i q group y c term n pol proc ex turns category gold ans status stock delta box source r z saved'.split())
d['b']=d.q.str.split(':').str[1]
d['f']=d.term.eq('length')&d.c.eq(0)
d['later']=d.term.eq('length')&d.c.gt(0)
d['ok']=d.term.eq('answer')
d['inp']=(d.proc-d.n).where(d.c.eq(0))
d['window']=pd.cut(d.s,[0,8,16,19,21,24,28,32,37,42])
d['bt']=d.box.str[0]
d['st']=d.source.str[1]
d['rate']=d.n.div(1+d.c).where(d.ok)
a=d[d.arm=='A']
w=d[d.s>=33]
v=w[w.arm=='A']
