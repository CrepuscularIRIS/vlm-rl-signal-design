from pathlib import Path
import json,gzip,hashlib,collections,csv
P=Path(__file__).resolve().parent
def data(tag):
 rows=list(map(json.loads,gzip.open(P.parent/(tag+'.jsonl.gz'))))
 old={int(r['i']):r for r in csv.DictReader(open(P.parent/(tag+'_rows.csv')))}
 out={}
 for x in rows:
  for side in ('pre','post'):
   after=int(side=='post'); count=x['k']-1+after
   sizes=x['sizes']+[x['postsize']]*after
   b=x['boxes'][:count]; text=x['post' if after else 'prompt']
   n=int(old[x['i']]['npost' if after else 'n'])
   assert text.count('<|image_pad|>')==len(sizes)==len(b)+1
   key=hashlib.sha256(json.dumps([tag,x['uid'],x['sha'],b,sizes,text],ensure_ascii=False).encode()).hexdigest()
   r=out.setdefault(key,dict(key=key,uid=x['uid'],sha=x['sha'],path=x['path'],case=x['case'],boxes=b,sizes=sizes,text=text,n=n,k=count,uses=[]))
   assert n==r['n'] and r['case']==x['case']
   r['uses'].append([x['i'],side,float(old[x['i']][side])])
 return sorted(out.values(),key=lambda r:(r['uid'],r['k'],r['key']))
if __name__=='__main__':
 b=data('B');s=data('S')
 def est(rows):return sum(r['n']*.00009+r['n']**2*3.e-9 for r in rows)
 target=(est(b)+est(s))*.5+5
 cut=min((i for i in range(1,len(b)) if b[i]['uid']!=b[i-1]['uid']),key=lambda i:abs(est(b[:i])-target))
 for tag,rows in [('B0',b[:cut]),('B1',b[cut:]),('S1',s)]:
  print(tag,len(rows),est(rows),max(r['n'] for r in rows))
  with gzip.open(tag+'.gz','wt') as f:
   for r in rows:print(json.dumps(r,ensure_ascii=False),file=f)
