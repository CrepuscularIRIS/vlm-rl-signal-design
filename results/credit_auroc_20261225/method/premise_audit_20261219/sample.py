from geometry import *
arms=['A51','B51','SG51']
p=Path('probe')
meta={m:{} for m in arms}
def additem(a,m):
 if a['uid'] not in refs:return
 u=a['uid'];x=D[u][m];assert a['run_id']==x['run']
 if x['end']!='answer' or x['n']==0 or x['y']:return
 cl=classify(x,refs[u])
 n=a['turns'][-1]['prompt_length']
 # reserve space for supplemental images
 gs=refs[u]['refs']
 if n+len(gs)*2100+680>32768 or len(gs)>4:return
 for t in a['turns'][:-1]:assert t.get('receipt') and t['parsed']['kind']=='grounding'
 meta[m][u]=dict(sha=B[u]['imgs'][0],gs=gs,case=Q[u],prompt=n,run=x['run'],t=[dict(s=t['parsed']['text'],receipt=t['receipt'],box=t['box_abs']) for t in a['turns'][:-1]],sizes=a['presented_images'],geometry=cl,initial=hashlib.sha256(a['initial_prompt'].encode()).hexdigest())
for arm,f in [('A51','a51.jsonl.gz'),('B51','natural.jsonl.gz')]:
 for m,a in map(json.loads,gzip.open(R/f)):
  if m==arm:additem(a,m)
with gzip.open('sg.gz') as f:
 next(f)
 for x in map(json.loads,f):additem(x,'SG51')
eligible=sorted(set.intersection(*(set(m) for m in meta.values())))
select=[];shas=set()
for bench in ('o3bench','treebench'):
 pop=sorted((u for u in eligible if Q[u]['benchmark']==bench),key=lambda u:hashlib.sha256(('20261219|reanswer|'+u).encode()).hexdigest())
 n=0
 for u in pop:
  h=B[u]['imgs'][0]
  if h in shas: continue
  shas.add(h);select.append(u);n+=1
  if n==16:break
 print(bench,len(pop),n);assert n==16
print(select)
for m in arms:
 xs=[meta[m][u] for u in select];print(m,collections.Counter(v['geometry']['hit'] for v in xs),max(v['prompt']for v in xs))
 (p/(m+'.json')).write_text(json.dumps(xs,ensure_ascii=False))
(p/'chosen.json').write_text(json.dumps(dict(eligible=eligible,chosen=select)))
