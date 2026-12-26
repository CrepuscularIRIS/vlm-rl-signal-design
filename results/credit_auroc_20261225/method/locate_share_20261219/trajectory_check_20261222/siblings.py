import json,pandas as pd,numpy as np,itertools,re,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
C=D.parents[2]/'ideaspark_run/condition-continue-credit'
P=D.parents[1]/'gold_paths_20261219'
x=pd.read_csv(P/'B16.csv.gz')
cap=json.load(open(P/'captions.json'))
S={(r['uid'],r['rep']):r for r in map(json.loads,open(C/'b_rc_training_20261206/receipts/headerfix1/step16/eval/baselines/B.jsonl')) if r['arm']=='K'}
print(len(S),len({r['prefix'] for r in S.values()}),len({r['natural_prefix'] for r in S.values()}))
items=[]
for a in x[x.n>=2].itertuples():
 u=a.uid;i=a.rep;r=S[u,i];s=cap[u+'/'+str(i)];v=r['turns'][0]
 assert s['boxes'][1]==v['box_abs'] and s['texts'][1]==v['text'].split('<grounding>')[0].strip()
 c=s['texts'][1].split('\n',2)[-1].split('</think>')[0].strip()
 items.append(dict(uid=u,rep=i,sha=a.family,prefix=r['prefix'],natural=r['natural_prefix'],k=a.n,typ=a.kind,Y=a.y,first=a.r1,G=a.r2,M=a.m2,body=c,caption=s['texts'][1],box=tuple(v['box_abs']),source=v['parsed']['source'],q=s['question'],sent=s['submitted'],gold=s['answer'],action=v['text']))
y=pd.DataFrame(items)
print(len(y),y.uid.nunique(),y.groupby('uid')[['prefix','natural','first']].nunique().max())
print(y.body.str.contains('observation_1',case=False).sum())
pairs=[]
for u,d in y.groupby('uid'):
 for a,b in itertools.combinations(d.itertuples(),2):
  assert a.prefix==b.prefix and a.first==b.first and a.sha==b.sha
  x1,y1,x2,y2=a.box;X1,Y1,X2,Y2=b.box;inter=max(0,min(X2,x2)-max(X1,x1))*max(0,min(Y2,y2)-max(Y1,y1))
  iou=inter/((X2-X1)*(Y2-Y1)+(x2-x1)*(y2-y1)-inter)
  pairs.append(dict(uid=u,i=a.rep,j=b.rep,body=a.body==b.body,full=a.caption==b.caption,samebox=a.box==b.box,samesrc=a.source==b.source,iou=iou,diffY=a.Y!=b.Y,diffG=abs(a.G-b.G),diffM=abs(a.M-b.M),n2=a.k==b.k==2,eqcost=a.k==b.k,typ=a.typ))
z=pd.DataFrame(pairs)
y.to_csv('siblings.csv',index=False);z.to_csv('sibling_pairs.csv',index=False)
for label,d in [('all',z),('equal',z[z.eqcost]),('body',z[z.body]),('full',z[z.full]),('box',z[z.samebox]),('boxsrc',z[z.samebox&z.samesrc]),('matched',z[z.samebox&z.samesrc&z.n2&~z.body]),('matched_choice',z[z.samebox&z.samesrc&z.n2&~z.body&(z.typ=='G2')]),('close',z[(z.iou>=.9)&z.n2&~z.body&z.samesrc])]:
 print(label,len(d),d.uid.nunique(),d.diffY.sum(),d[d.diffY].uid.nunique(),(d.diffG>.1).sum(),d.diffM.max())
print(z[z.samebox&z.samesrc&z.n2&~z.body].sort_values('diffG',ascending=False).head(9).round(4).to_string(index=False))
