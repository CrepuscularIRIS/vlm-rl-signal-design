from common import *
import csv,collections
from collections import Counter
E=next((ROOT/'method/hybrid_k0_eval_20261220/raw').glob('eval*/evaluator'))
sys.path.insert(0,str(E))
from crop_geometry import executed_box
from present import present_size
Q={(r['uid'],int(r['t'])):r for r in csv.DictReader(open(ROOT/'method/recovery_source_20261221/turns.csv')) if r['arm']=='B51'}
Z=C/'depth_how_16_20261215_v1/history_condition_1216/b11_recovery/natural.jsonl.gz'
hist={z['uid']:z for arm,z in map(json.loads,gzip.open(Z)) if arm=='B51' and z['n_crops']>=2}
for tag in ['S','B']:
 rows=list(map(json.loads,gzip.open(tag+'.jsonl.gz')))
 q=sorted(rows,key=lambda r:r['sha'])
 print(tag,len(q),len(set(r['uid'] for r in q)),len(set(r['sha'] for r in q)))
 for r in q:
  u=r['uid'];j=r['k']-1;im=source(r['path'],r['sha'])
  if tag=='B':
   z=Q[u,r['k']]
   assert json.loads(z['box'])==r['boxes'][-1] and int(z['y'])==r['y']
   assert int(z['before']=='zero')==int(r['never'])
   assert r['token_gap']==1 and r['prompt_gap']==0 and hist[u]['turns'][j]['text']==r['action']
   assert r['case']['images']==hist[u]['images'] and r['case']['answer']==hist[u]['gt']
   assert int(z['current_touch'])==int(any(max(b[0],g[0])<min(b[2],g[2]) and max(b[1],g[1])<min(b[3],g[3]) for b in [r['boxes'][-1]] for g in r['refs']))
  assert r['prompt'].count('<|image_pad|>')==r['k']
  rects=[[0,0,*im.size]]+r['boxes']
  sizes=r['sizes']+[r['postsize']]
  assert all(list(present_size(b[2]-b[0],b[3]-b[1]))==s for b,s in zip(rects,sizes,strict=True))
  a=json.loads(re.search(r'<grounding>(.*?)</grounding>',r['action'],re.S)[1])
  idx=0 if a['source']=='original_image' else int(a['source'].split('_')[-1])
  assert idx<r['k'] and list(executed_box(a['bbox_2d'],rects[idx],im.size,56))==r['boxes'][-1]
 print(tag,'verified sources, sizes, executed boxes, receipts',len(q))
print('overlapping families',len(set(r['sha'] for r in rows)&set(r['sha'] for r in map(json.loads,gzip.open('S.jsonl.gz')))))
