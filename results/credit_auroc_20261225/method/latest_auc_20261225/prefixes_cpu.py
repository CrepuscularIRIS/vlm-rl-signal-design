import os,json,hashlib
import run_train_sgr as R
from transformers import AutoProcessor
import pyarrow.parquet as pq
from caption_contracts import raw_image_prompt
P=R.P
proc=AutoProcessor.from_pretrained(os.environ['B16'],local_files_only=True)
out={}
v={r['uid']:r for r in json.load(open('panel.json')) if r['options']}
for r in pq.read_table(P.POOL).to_pylist():
 u=r['uid']
 if u not in v: continue
 assert R.sha(r['images'][0])==v[u]['sha']
 h=R.init(proc,r)
 out[u]=dict(ids=raw_image_prompt(h['ids'],h['grid'],proc),state=P.digest(h['ids']),nt=len(h['ids']),turn=P.train.TURN_MAX_TOKENS,path=r['images'][0],sha=v[u]['sha'])
assert len(out)==len(v)
json.dump(out,open('prefixes.json','w')); print(len(out))
