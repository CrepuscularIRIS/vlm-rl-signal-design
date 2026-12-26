import pandas as pd,json,sys
from PIL import Image
from hashlib import sha256
x=pd.read_json('requests.jsonl',lines=True)
for arg in sys.argv[1:]:
 u,i=arg.split('/')
 d=x[(x.uid.str.endswith('_'+u))&(x.rep==int(i))]; a=d.iloc[0]
 print(u,i,a.question[:269],a.gold,'exact',bool(a.exact))
 for w in d.itertuples():
  print(w.k,'%.3f>%.3f>%.3f |%+.2f'%(w.pre,w.mid,w.post,w.base),w.box,w.source[:5],w.caption[:269])
 print(a.submit[-255:])
