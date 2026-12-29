import csv,statistics as st
from collections import Counter
from pathlib import Path
p=Path(__file__).resolve().parent
with (p/'items.csv').open() as f:data=list(csv.DictReader(f))
a,h='Standard8B','History8B'
names=dict(visualprobe_hard='VP-Hard',vstar='V*',o3bench='O3-Bench',treebench='TreeBench',aperture_zh='Aperture 中文',docgallery='DocGallery')
assert len({(r['model'],r['id']) for r in data})==len(data)
def save(name,rows):
 with (p/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def stats(rows):
 n=len(rows);s=[r for r in rows if r['submitted']=='1'];c=[int(r['crops']) for r in rows]
 y=sum(int(r['strict']) for r in rows);z=sum(int(r['strict']) for r in s)
 assert y==z
 causes=Counter(r['cause'] for r in rows)
 v=[int(r['content']) for r in rows if r['content']]
 pct=lambda x,t:round(100*x/t,3) if t else ''
 return dict(n=n,correct=y,acc=pct(y,n),submitted=len(s),submit_pct=pct(len(s),n),not_submitted=n-len(s),submitted_correct=z,submitted_acc=pct(z,len(s)),abstain=causes['abstain'],context=causes['context_guard'],other_missing=n-len(s)-causes['context_guard'],crops=sum(c),mean=round(st.mean(c),3),median=st.median(c),zero=c.count(0),gt5=sum(i>5 for i in c),gt11=sum(i>11 for i in c),content_positive=sum(v),content_pending=n-len(v),content_pct=pct(sum(v),n) if len(v)==n else '')
scores=[];pairs=[];bins=[]
for b in [*names,'first5']:
 allrows=[r for r in data if r['bench']==b or (b=='first5' and r['bench']!='docgallery')]
 for label in ['all']+sorted({l for r in allrows for l in r['labels'].split('|') if l and b!='first5'}):
  rows=[r for r in allrows if label=='all' or label in r['labels'].split('|')]
  x,y=[{r['id']:r for r in rows if r['model']==m} for m in (a,h)]
  assert y.keys()<=x.keys()
  ids=x.keys()&y.keys()
  for m,t in [(a,x),(h,y)]:
   if not t:continue
   scores.append(dict(bench=b,subset=label,model=m,**stats(list(t.values()))))
   if label=='all':
    for k,n in sorted(Counter(int(r['crops']) for r in t.values()).items()):bins.append(dict(bench=b,model=m,crops=k,n=n))
  for scope,sel in [('paired',ids),('both',[i for i in ids if x[i]['submitted']==y[i]['submitted']=='1'])]:
   if not sel:continue
   l,r=[stats([t[i] for i in sel]) for t in (x,y)]
   up=sum(x[i]['strict']<y[i]['strict'] for i in sel);down=sum(x[i]['strict']>y[i]['strict'] for i in sel)
   assert up-down==r['correct']-l['correct']
   pairs.append(dict(bench=b,subset=label,scope=scope,n=len(sel),standard=l['correct'],history=r['correct'],up=up,down=down,net=up-down,pp=round(100*(up-down)/len(sel),3),std_submit=l['submitted'],hist_submit=r['submitted'],std_crops=l['mean'],hist_crops=r['mean'],same_batch=sum(x[i]['batch']==y[i]['batch'] for i in sel)))
save('scores.csv',scores);save('pairs.csv',pairs);save('crop_histogram.csv',bins)
