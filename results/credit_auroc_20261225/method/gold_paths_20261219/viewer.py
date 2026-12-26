from paths import *
from collections import defaultdict
from PIL import Image
assets=json.load(open('../premise_audit_20261219/paths.json'))
d=defaultdict(list)
cap=json.load(open('captions.json'))
verified={}
def add(key,sha,arm,obj,r,m,note):
 if sha not in verified:
  p=Path(assets[sha])
  assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
  verified[sha]=p.as_uri()
 assert len(obj['boxes'])+1==len(r)==len(m)==len(obj['texts'])
 d[key].append(dict(**obj,arm=arm,img=verified[sha],r=r,m=m,note=note))
for t in pd.read_csv('B16.csv.gz').itertuples():
 obj=cap[t.uid+'/'+str(t.rep)]
 add('B16 · '+t.uid,t.family,'路径 '+str(t.rep),obj,*[[getattr(t,k+str(i)) for i in range(t.n+1)] for k in 'rm'],t.kind+('  答对' if t.y else '  答错'))
if Path('three_arm_steps.csv').exists():
 s=pd.read_csv('three_arm_steps.csv')
 cache=json.load(gzip.open('../premise_audit_20261219/cache.gz'))
 p=pd.read_csv('three_arm.csv').set_index(['arm','uid'])
 for arm in ['A51','B51','SG51']:
  replies=defaultdict(list)
  for x in map(json.loads,open('../premise_audit_20261219/probe/receipt/'+arm+'_results.jsonl')):
   if x['variant'] in ['raw','neutral']:replies[x['uid']].append(x)
  for a in json.load(open(f'cloud/{arm}.json')):
   c=a['case'];u=c['uid'];b=s[(s.arm==arm)&(s.uid==u)];row=p.loc[arm,u]
   obj=dict(question=c['question'],answer=c['answer'],submitted=row.submitted,texts=[t['s'].split('<grounding>')[0] for t in a['t']]+[cache[u][arm]['t'][-1]],boxes=[t['box'] for t in a['t']])
   assert len(replies[u])==8
   obj['replies']=[('原文' if x['variant']=='raw' else '中性')+'  '+str(x['rep']+1)+'   '+('答对' if x['y'] else '答错')+'  ·  '+str(x['ans'])+'\n'+x['text'] for x in replies[u]]
   add('三臂 · '+u,a['sha'],arm,obj,b.raw.tolist(),b.neutral.tolist(),f'重答  {row.Fraw}/4 → {row.Fneutral}/4')
print(len(d),sum(map(len,d.values())),len(verified))
Path('viewer.html').write_text(Path('template.html').read_text().replace('/*DATA*/',json.dumps(d,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')))
