import glob,json,re,csv
from pathlib import Path
records=[]
for f in sorted(glob.glob('receipt/*_results.jsonl')):
 for a in map(json.loads,open(f)):
  if not a['y']:continue
  arm=a['arm'];u=a['uid'];t=a['text'].split('commit',1)[-1].split('</think>')[0].strip()
  records.append(dict(id=len(records)+1,arm=arm,uid=u,variant=a['variant'],rep=a['rep'],answer=a['ans'],reason=t))
with open('strict_hits.csv','w') as fout:
 w=csv.DictWriter(fout,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
if __name__=='__main__':
 import sys
 for a in records:
  if a['variant']==sys.argv[1]:print(a['id'],a['arm'],a['uid'].split(':')[1],a['answer'],a['reason'][-220:])
