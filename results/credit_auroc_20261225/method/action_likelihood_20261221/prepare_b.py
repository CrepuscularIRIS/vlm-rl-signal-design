from common import *
from collections import Counter
import csv
p=processor(B);t=p.tokenizer
M=ROOT/'method'
a=read(C/'sg51_mentor_20261219/raw/B51.json')
q={z['uid']:z for z in map(json.loads,open(next((C/'sg51_mentor_20261219/raw').glob('eval*/cases.jsonl'))))}
m=read(M/'premise_audit_20261219/paths.json')
ref={x['uid']:x for x in map(json.loads,open(C/'evidence_acquisition_readout_audit_20261204/ROWS.jsonl')) if x['scope']=='B11' and x['model']=='Standard'}
Z=C/'depth_how_16_20261215_v1/history_condition_1216/b11_recovery/natural.jsonl.gz'
v={z['uid']:z for arm,z in map(json.loads,gzip.open(Z)) if arm=='B51' and z['uid'] in ref}
print(len(v))
rows=[]; delt=Counter()
for u,r in v.items():
 rr=ref[u]['refs'];boxes=r['boxes_abs'];h=a[u]['imgs'];pr=r['initial_prompt']
 assert len(h)==1 and r['gt']==q[u]['answer'] and r['strict']['correct']==a[u]['correct']
 def touch(b):return any(max(b[0],g[0])<min(b[2],g[2]) and max(b[1],g[1])<min(b[3],g[3]) for g in rr)
 for j,b in enumerate(boxes):
  z=r['turns'][j]; assert b==z['box_abs']
  nxt=after(pr,z)
  if j and not touch(boxes[j-1]):
   k=j+1;text=z['text'];assert z['finish']=='stop' and len(r['presented_images'])==len(boxes)+1
   ids,fields=parts(t,text)
   gold(t,j,q[u]);gold(t,k,q[u])
   sizes=r['presented_images'][:k]
   n=len(t.encode(pr,add_special_tokens=False))+sum(w*l//1024-1 for w,l in sizes)
   delt[n-z['prompt_length'],z['n_tokens']-len(ids)]+=1
   row=dict(i=len(rows),uid=u,k=k,rep=0,sha=h[0],path=m[h[0]],boxes=boxes[:k],sizes=sizes,prompt=pr,action=text,refs=rr,case=q[u],y=int(a[u]['correct']),prefix=hashlib.sha256((h[0]+pr).encode()).hexdigest(),post=nxt,postsize=r['presented_images'][k],never=not any(map(touch,boxes[:j])),n=n,token_gap=z['n_tokens']-len(ids),prompt_gap=n-z['prompt_length'])
   rows.append(row)
  pr=nxt
print(len(rows),delt,sum(x['never'] for x in rows))
assert len(rows)==383 and sum(x['never'] for x in rows)==156
with gzip.open('B.jsonl.gz','wt') as f:
 for x in sorted(rows,key=lambda r:(not r['never'],r['uid'],r['k'])):
  print(json.dumps(x,ensure_ascii=False),file=f)
