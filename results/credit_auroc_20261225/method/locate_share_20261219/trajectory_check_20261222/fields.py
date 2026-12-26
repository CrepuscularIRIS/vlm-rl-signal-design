from pathlib import Path
import hashlib, json, gzip, re, csv
import pandas as pd
from tokenizers import Tokenizer
C=Path(__file__).resolve().parents[3]/'ideaspark_run/condition-continue-credit'
tok=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
x=[json.loads(s) for s in open('requests.jsonl')]
decoded={}
fn=None
rows=[]
for r in x:
 if fn!=r['trace']:
  fn=r['trace']
  raw={t['rep']:[v for v,a in t['segments'] if a] for t in json.load(gzip.open(C/'soft_anchor_s2_independent_20261208/traces'/fn))}
 ids=raw[r['rep']][r['k']-1]
 assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()==r['request_ids']
 for i in set(ids)-decoded.keys(): decoded[i]=tok.decode([i],skip_special_tokens=True)
 parts=[decoded[i] for i in ids]
 s=''.join(parts)
 if s.strip()!=r['req']:
  s=tok.decode(ids,skip_special_tokens=True)
  bounds=[len(tok.decode(ids[:i],skip_special_tokens=True)) for i in range(len(ids)+1)]
  parts=[s[a:b] for a,b in zip(bounds,bounds[1:])]
 assert s.strip()==r['req'],(s,r['req'])
 a=s.index(r['caption'])
 ranges={'caption':(a,a+len(r['caption'])),'box':re.search(r'"bbox_2d"\s*:\s*(\[.*?\])',s).span(1),'source':re.search(r'"source"\s*:\s*"([^"]+)"',s).span(1)}
 d=dict.fromkeys([*ranges,'other'],0)
 idx=0
 for i,part in zip(ids,parts):
  end=idx+len(part)
  tag=[k for k,(l,h) in ranges.items() if max(l,idx)<min(h,end) or (not part and decoded[i] and l<idx<h)]
  assert len(tag)<=1, (tag,ranges,s,decoded[i],idx)
  d[tag[0] if tag else 'other']+=1
  idx=end
 assert sum(d.values())==len(ids)
 rows.append(dict(uid=r['uid'],rep=r['rep'],k=r['k'],n=r['n'],tokens=len(ids),**d))
p=pd.DataFrame(rows).merge(pd.read_csv('all_turns.csv'),on=['uid','rep','k','n'],how='left',validate='1:1')
p.to_csv('fields.csv',index=False)
for f in [p[p.k>1],p[p.base.notna()]]:
 for w in [f.tokens**0,f.base.abs(),f.back.abs()]:
  print(len(f),{k:round((f[k]*w).sum()/(f.tokens*w).sum(),4) for k in ['caption','box','source','other']})
print('trajectory totals',sum((p.tokens*p.base.abs()).fillna(0)),sum((p.tokens*p.back.abs()).fillna(0)))
