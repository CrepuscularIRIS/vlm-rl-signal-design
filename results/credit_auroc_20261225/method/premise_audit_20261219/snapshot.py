# Describe available responses explicitly, never fill an API judgment by imputation.
import summarize as a,sys
from pathlib import Path
import json
p,_=a.ingest(a.out,a.md);s,_=a.ingest(a.dst,'glm-5.4')
omissions=sorted(set((u,m) for u in a.idx for m in a.arms)-set(p))
miss2=sorted(set(k for k,(v,f) in p.items() if a.want(*k,v[1]))-set(s))
assert len(omissions)<50 and len(miss2)<30
print('incomplete',len(omissions),len(miss2))
Path('omissions.json').write_text(json.dumps(dict(screen=omissions,review=miss2),indent=2))
for name in ['SG51_B11','SG51check']:
 data=json.load(open(a.G/(name+'.json')))
 assert a.D.keys()==data.keys()
 for u,l in data.items():
  x=a.D[u]['SG51'];assert (l['correct'],l['crops'],l['end'])==(x['y'],x['n'],x['end'])
assert len(a.paths)==len(a.wanted)==6719 and int((a.G/'sequence.exit').read_text())==0
t=a.make();assert len(t)==24888
t.loc[(t.y==1)&(t.primary=='?'),'primary']='C'
t.loc[(t.end!='answer')&(t.primary=='?'),'primary']='P'
t['screened']=t.screen_receipt.ne('').astype(int)
t.loc[t.screened.eq(0),'screen']='?'
t.to_csv('trajectories.csv',index=False,encoding='utf-8-sig')
Path('usage.json').write_text(json.dumps(dict(screen=a.ingest(a.out,a.md)[1],review=a.ingest(a.dst,'glm-5.4')[1],sha_sources=len(a.paths),families=t.family.nunique(),missing_first=len(omissions),missing_second=len(miss2)),indent=2))
a.stats(t)
