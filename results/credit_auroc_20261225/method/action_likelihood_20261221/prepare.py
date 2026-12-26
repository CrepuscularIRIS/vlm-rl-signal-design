from common import *
import csv
p=processor(S);t=p.tokenizer
q={x['uid']:x for x in json.load(gzip.open(G/'panel.json.gz'))}
m=read(ROOT/'method/premise_audit_20261219/paths.json')
sigs=read(G/'sig.json')
a={(x['uid'],x['rep']):x for x in map(json.loads,open(C/'b_rc_training_20261206/receipts/headerfix1/step16/eval/baselines/B.jsonl')) if x['arm']=='K'}
refs=read(C/'depth_how_16_20261215_v1/target_boxes.json')
z=list(csv.DictReader(open(ROOT/'method/plan_bbox_20261221/comparison/direction_rows.csv')))
with gzip.open('S.jsonl.gz','wt') as f:
 for i,x in enumerate(z):
  u=x['uid'];k=int(x['k']);rep=int(x['rep']);r=a[u,rep];h=q[u];v=h['trajectory']
  turns=[v['turns'][0]]+r['turns']
  assert r['boxes'][k-1]==json.loads(x['box']) and r['boxes'][k-2]==json.loads(x['prev']) and x['sha']==h['sha'] and int(x['y'])==r['Y']
  pr=v['initial_prompt']
  for j in range(k-1):pr=after(pr,turns[j])
  text=turns[k-1]['text'];assert turns[k-1]['finish']=='stop'
  row=dict(i=i,uid=u,k=k,rep=rep,sha=h['sha'],path=m[h['sha']],boxes=r['boxes'][:k],sizes=r['presented_images'][:k],prompt=pr,action=text,refs=refs[u],case=h['case'],y=r['Y'],prefix=sigs[u][str(rep)][k-2],post=after(pr,turns[k-1]),postsize=r['presented_images'][k])
  ims=images(row);d=sig(t.encode(pr,add_special_tokens=False),ims)
  assert d==row['prefix'],(u,k,d,row['prefix'],row['sizes'])
  assert sig(t.encode(row['post'],add_special_tokens=False),ims+[source(row['path'],row['sha']).crop(row['boxes'][-1]).resize(row['postsize'],Image.Resampling.LANCZOS)])==sigs[u][str(rep)][k-1]
  ids,fields=parts(t,text)
  gold(t,k-1,row['case'])
  print(json.dumps(row,ensure_ascii=False),file=f)
  if i%50==0:print(i,u,k,fields['box'],t.decode([ids[j] for j in fields['cap']]))
print('verified',len(z))
