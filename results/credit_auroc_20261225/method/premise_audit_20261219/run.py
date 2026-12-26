from audit import *
import argparse,signal
ap=argparse.ArgumentParser()
ap.add_argument('--cap',type=int,default=99999);ap.add_argument('--batch',type=int,default=5);ap.add_argument('--rpm',type=int,default=55);ap.add_argument('--workers',type=int,default=20)
op=ap.parse_args()
status=Path('journal.jsonl')
p=sysmsg.replace('One output per ID','Return one output per ID including EVERY pass and invalid, no omission').replace('For C or P use 0|0|0|-.','For C use 0|0|0|fixed if explicitly corrected an earlier factual mistake, else 0|0|0|pass. For P use 0|0|0|invalid.').replace('1Z|C|0|0|0|-','1Z|C|0|0|0|pass')
Path('prompt.txt').write_text(p)
def todo():
 covered=set()
 for f in out.glob('*.json'):
  x=json.load(open(f));covered.update(tuple(x['keys'][k]) for k in x['valid'])
 jobs=[];cur=[];w=0
 uq=sorted(idx,key=lambda u:hashlib.sha256(('audit'+u).encode()).digest())
 # random blocks, shrink if many crops/long or multi-reference
 for u in uq:
  a=[(l,m) for l,m in zip('XYZ',order(u)) if (u,m) not in covered]
  if not a or not all(h in paths for h in B[u]['imgs']):continue
  n=sum(len(text(D[u][m]))//3+155*D[u][m]['n']+65 for _,m in a)+500*len(B[u]['imgs'])+len(Q[u]['question'])//3
  if cur and (len(cur)>=op.batch or w+n>23500):jobs.append(cur);cur=[];w=0
  cur.append((u,a));w+=n
 if cur:jobs.append(cur)
 print('covered',len(covered),'jobs',len(jobs),'ready',sum(len(a) for j in jobs for _,a in j),flush=True)
 return jobs[:op.cap]
def compose(job):
 parts=[]; keys={}
 for i,(u,arms) in enumerate(job,1):
  q=Q[u];dat,wh=page(u,i,arms)
  s=f'Item {i} original {wh}. Question: '+q['question']+'\nReference: '+str(q['answer'])+'\n'
  for l,m in arms:
   x=D[u][m];key=str(i)+l;keys[key]=(u,m);state='C' if x['y'] else 'P' if x['end']!='answer' else 'wrong'
   s+=f'\nID {key} [{state}]\n'+text(x)+'\n'
  parts.extend([txt(s),pic(dat)])
 parts.append(txt('Output exactly one line for EACH of '+', '.join(keys)+', including all C and P.'))
 return parts,keys
lock=threading.Lock();sched=[0];halt=threading.Event();results=collections.Counter()
def process(job):
 rid=hashlib.sha256(json.dumps(job).encode()).hexdigest()[:20]
 try:
  if halt.is_set():return
  parts,keys=compose(job)
  with lock:
   due=max(time.time(),sched[0]);sched[0]=due+60/op.rpm
  if halt.wait(max(0,due-time.time())):return
  a=ask(parts,p,maxt=1800)
  if a['model']!=md:raise ValueError('unexpected-model')
  v=parse(a['msg'],keys);a.update(keys=keys,valid=v)
  f=out/(rid+'_'+str(time.time_ns())+'.json')
  tmp=f.with_suffix('.partial');tmp.write_text(json.dumps(a,ensure_ascii=False));os.replace(tmp,f)
  rec=dict(rid=rid,submitted=len(keys),ok=len(v),err='',seconds=a['seconds'],cost=a['tokens'],time=time.time())
 except Exception as e:
  rec=dict(rid=rid,submitted=0,ok=0,err=(str(e)[:65] if isinstance(e,(ValueError,AssertionError)) else type(e).__name__),time=time.time())
 with lock:
  with status.open('a') as f:f.write(json.dumps(rec)+'\n')
  results['requests']+=1;results['valid']+=rec['ok'];results['expected']+=rec['submitted'];results['errors']+=bool(rec['err'])
  if rec['err'] or results['requests']%20==0:print(time.strftime('%T'),dict(results),rec['err'],flush=True)
  if rec['err'] in ('http401','http403','unexpected-model') or (results['errors']>=8 and results['errors']>0.24*results['requests']):halt.set()
  if Path('PAUSE').exists():halt.set()
if __name__=='__main__':
 jobs=todo()
 with ThreadPoolExecutor(op.workers) as pool:list(pool.map(process,jobs))
 print('finished',dict(results),flush=True)
