"""Recount existing logs. No API calls, model runs, fitting or new labels."""
from pathlib import Path
import json,csv,hashlib,itertools
from collections import defaultdict,Counter
d=Path(__file__).resolve().parent
b=d.parents[1]/'ideaspark_run/condition-continue-credit/behavior_testbed'
l=b/'r51_four_state_20261203'
a=b/'three_state_api_20261203'
q=b/'three_state_passk_extra_20261203'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p,digest):
 assert sha(p)==digest
 return [json.loads(r) for r in p.open()]
def save(name,rows):
 with (d/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def infra(r):
 t=r['terminal']
 return t in ('provider_paused','route_paused','http_error','model_mismatch','runner_error') or t.startswith(('transport_','envelope_'))
v=load(a/'VERIFICATION.json')
u=load(q/'VERIFICATION.json')
assert v['panel_sha']==load(l/'source_contract.json')['panel_sha']==u['panel_sha256']==sha(q/'panel.json')
D=defaultdict(dict)
def add(m,r):
 k=r['uid'],r['arm'],r['rep']
 assert k not in D[m] or infra(D[m][k])
 D[m][k]=r
for m in ['SFT','Standard','R51']:
 name=m+'_B5'
 chk=load(l/'SUMMARY.json')['verification'][name]
 assert chk['score_replay'] and chk['all_prefixes_match']
 for r in read(l/'results'/(name+'.jsonl'),chk['raw_sha256']):add(m,r)
for fn,h in v['source_files'].items():
 for r in read(a/fn,h): add({'glm':'GLM','ds1':'DS','ds2':'DS'}[r['route_api']],r)
nm='Qwen3-VL-4B-Instruct_JSON'
for r in read(q/(nm+'.jsonl'),u['models'][nm]['raw_sha256']):add('QwenBaseJSON',r)
U=sorted({k[0] for k in D['Standard']})
A='CBMT'
assert len(U)==12 and len(D)==6
for m,rows in D.items():
 assert set(rows)=={(id,arm,i) for id in U for arm in [*A,'C_ref'] for i in (range(8) if arm!='C_ref' else [-1])}
 assert not any(map(infra,rows.values()))
for key in D['GLM']:
 assert D['GLM'][key]['initial_sha']==D['DS'][key]['initial_sha']==D['QwenBaseJSON'][key]['initial_sha']
F=set(load(b/'metric_revision_20261203/core_metrics.json')['common_families'])
assert len(F)==7 and F=={i for i in U if all(D[m][i,'C_ref',-1]['Y'] for m in list(D)[:5])}
def record(r):
 n=r.get('delivered_new_crops')
 if n is None:n=sum(t['status']=='crop' for t in r['turns'])
 y=int(r['Y']);ok=int(r['terminal']=='answer')
 assert 0<=n<=4 and ok>=y
 return (n,y,ok)
fam=[]
for m,rows in D.items():
 for arm,id in itertools.product(A,U):
  z=[record(rows[id,arm,i]) for i in range(8)]
  pos=[n for n,y,ok in z if n>0 and ok]
  byN=[n for n in set(pos) if {y for c,y,ok in z if c==n and ok}=={0,1}]
  out=[y for n,y,ok in z if n>0 and ok]
  fam.append(dict(model=m,arm=arm,uid=id,fixed7=int(id in F),correct=sum(y for n,y,ok in z),wrong_answer=sum(ok-y for n,y,ok in z),other=sum(1-ok for n,y,ok in z),calls=sum(n for n,y,ok in z),answered_new=len(out),correct_new=sum(out),wrong_new=len(out)-sum(out),mixed_new=int(set(out)=={0,1}),same_cost_mixed=int(bool(byN)),cost_detail=' '.join(f'{n}:{sum(y for c,y,ok in z if c==n and ok)}/{pos.count(n)}' for n in sorted(set(pos)))))
save('families.csv',fam)
stat=[]
for scope,m,arm in itertools.product(['all12','fixed7'],D,A):
 g=[r for r in fam if r['arm']==arm and r['model']==m and (scope=='all12' or r['fixed7'])]
 cnt={k:sum(r[k] for r in g) for k in list(g[0])[4:-1]}
 assert cnt['correct']+cnt['wrong_answer']+cnt['other']==len(g)*8
 stat.append(dict(scope=scope,model=m,arm=arm,n=len(g)*8,**cnt))
save('summary.csv',stat)
for s in csv.DictReader((b/'five_model_cbmt_20261203/table.csv').open()):
 m={'4K SFT':'SFT','SFT+GRPO (51)':'Standard','Reset+GRPO (51)':'R51','GLM-5.4':'GLM','DeepSeek-v4.1-flash':'DS'}[s['model']]
 v1=next(t for t in stat if (t['scope'],t['model'],t['arm'])==(s['scope'],m,s['state']))
 assert v1['correct']==int(s['correct']) and abs(v1['calls']/v1['n']-float(s['new_crops']))<1e-7
for arm in A:
 for flag in ['mixed_new','same_cost_mixed']:
  sets={m:{r['uid'].split(':')[1] for r in fam if r['model']==m and r['arm']==arm and r[flag]} for m in D}
  print(arm,flag, {m:len(s) for m,s in sets.items()}, 'StdGLMDS',sorted(set.intersection(*(sets[m] for m in ['Standard','GLM','DS']))),'allJSON', sorted(set.intersection(*(sets[m] for m in ['QwenBaseJSON','GLM','DS']))))
# Sensitivity only. Preserve Y and the original scorer.
from collections import Counter
gold={r['uid']:r['gold'] for r in load(q/'panel.json')}
diag=[]
for m in D:
 for arm,id in itertools.product(A,U):
  for i in range(8):
   row=D[m][id,arm,i]
   n,y,ok=record(row)
   ans=str(row['turns'][-1]['parsed']['answer']).strip() if ok else ''
   kind='correct' if y else 'no_answer' if not ok else 'unclear' if ans.upper()=='UNCLEAR' else 'strict_miss'
   diag.append(dict(model=m,arm=arm,uid=id,rep=i,n=n,gold=gold[id],answer=ans,kind=kind,terminal=row['terminal']))
save('endpoints.csv',diag)
for m in D:
 for arm in 'BM':
  sub=[r for r in diag if r['model']==m and r['arm']==arm]
  print(m,arm,Counter(r['kind'] for r in sub), Counter(r['terminal'] for r in sub if r['kind']=='no_answer'))
over=[]
for panel in ['Standard','QwenBaseJSON']:
 for include in (True,False):
  for arm,id in itertools.product(A,U):
   vals=[]
   for m in (panel,'GLM','DS'):
    pairs=[(r['n'],r['kind']=='correct') for r in diag if r['arm']==arm and r['uid']==id and r['model']==m and r['n'] and r['kind']!='no_answer' and (include or r['kind']!='unclear')]
    costs={n for n,y in pairs if (n,not y) in pairs}
    vals.append((len(set(y for n,y in pairs))==2,costs))
   common=set.intersection(*(v[1] for v in vals))
   if all(v[0] for v in vals):
    over.append(dict(panel=panel,include_unclear=int(include),arm=arm,uid=id,within_each=int(all(v[1] for v in vals)),exact_common_n=' '.join(map(str,sorted(common)))))
save('overlap.csv',over)
views=[]
for m in ['Standard','GLM','DS']:
 for i in range(8):
  r=D[m]['o3bench:207','T',i]
  n,y,ok=record(r)
  boxes=[v['box'] for v in r['views'][2:2+n]] if m=='Standard' else [t['actual_box'] for t in r['turns'] if t['status']=='crop']
  assert len(boxes)==n
  views.append(dict(model=m,rep=i,n=n,Y=y,answer=r['turns'][-1]['parsed']['answer'] if ok else '',terminal=r['terminal'],boxes=boxes))
save('207_T.csv',views)
