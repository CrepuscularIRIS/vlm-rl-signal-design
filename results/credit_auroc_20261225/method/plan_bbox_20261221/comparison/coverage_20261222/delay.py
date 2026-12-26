"""Classify first completion of reference coverage. Diagnostic only."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
sys.path.insert(0,str(root.parent))
from data import z,panel
from common import cover,np,pd
x=pd.read_csv(root/'a51_official.csv').set_index('uid')
rows=[]
for u,p in panel.items():
 a=z[u]['A51'];bs=a['b']
 frac=np.array([[cover(b,t) for t in p['refs']] for b in bs])
 for threshold in [.5,.75,.9,1.]:
  hit=frac>=threshold
  idx=np.where(np.logical_or.accumulate(hit,axis=0).all(1))[0]
  j=int(idx[0]) if len(idx) else -1
  if threshold==.9:assert j+1==x.at[u,'all_turn']
  span=0;adj=False;adjreq=False;everone=hit.all(1).any()
  if j>=0:
   span=next(k for k in range(1,j+2) if hit[j+1-k:j+1].any(0).all())
   if j>0:
    adj=(hit[j-1]&~hit[j]).any()
    adjreq=not np.delete(hit[:j+1],j-1,axis=0).any(0).all()
  assert not adjreq or adj
  cat='missing' if j<0 else 'first' if j==0 else 'last_alone' if span==1 else 'pair' if span==2 else 'longer'
  rows.append(dict(uid=u,bench=p['bench'],family=x.at[u,'family'],nt=len(p['refs']),n=len(bs),y=a['y'],threshold=threshold,t=j+1,span=span,adj=int(adj),adjreq=int(adjreq),any_single=int(everone),cat=cat))
s=pd.DataFrame(rows)
s.to_csv(root/'delay_items.csv',index=False)
summary=[]
for tau,d in s.groupby('threshold'):
 for tag,f in [('all',d),*d.groupby('bench')]:
  for name,m in f.groupby('cat'):
   summary.append(dict(threshold=tau,group=tag,cat=name,N=len(m),correct=m.y.sum(),by5=(m.t.between(1,5)).sum(),adj=m.adj.sum(),adjreq=m.adjreq.sum(),ever_one=m.any_single.sum()))
q=pd.DataFrame(summary);q.to_csv(root/'delay_summary.csv',index=False)
print(q[(q.group=='all')|(q.threshold==.9)].to_string(index=False))
h=s[(s.threshold==.9)&(s.t>1)]
print('late',len(h),h.family.nunique(),h.y.sum())
print(pd.crosstab(h['span'],h.y))
print(pd.crosstab(h.adjreq,h.y))
print(pd.crosstab(h[h.t<=5].cat,h[h.t<=5].y))
from data import q,ps,fam
from PIL import Image
gold=pd.read_csv(root.parents[2]/'gold_paths_20261219/three_arm_steps.csv').query('arm=="A51"')
joined=h.merge(gold[['uid','k','T','raw','neutral','raw_step','neutral_step']],left_on=['uid','t'],right_on=['uid','k'],validate='1:1')
assert (joined['T']==joined.n).all()
joined.to_csv(root/'delay_gold.csv',index=False)
print('Gold',gold.uid.nunique(),len(joined),joined.y.sum())
cards=[]
for u in ['o3bench:244','treebench:48']:
 a=z[u]['A51']
 im=Image.open(ps[fam(u)]).convert('RGB')
 assert im.size==tuple(panel[u]['size'])
 for i,b in enumerate(a['b'],1):
  pic=im.crop(b);pic.thumbnail((700,430));pic.save(root/(u.replace(':','_')+'_'+str(i)+'.jpg'),quality=93)
 cards.append({'uid':u,'question':q[u],'gold':panel[u]['gt'],'submitted':a['a'],'boxes':a['b'],'turns':a['t'],'refs':panel[u]['refs'],'scores':gold[gold.uid==u].to_dict(orient='records')})
import json
(root/'delay_examples.json').write_text(json.dumps(cards,indent=2,ensure_ascii=False).replace('NaN','null'))
