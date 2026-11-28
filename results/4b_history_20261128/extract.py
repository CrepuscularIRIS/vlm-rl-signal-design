#!/usr/bin/env python3
"""Read training artifacts in place; emit numeric-only source records to stdout."""
import pathlib, re, json, hashlib, math, ast, datetime, collections, sys
ROOT=pathlib.Path(sys.argv[1]).resolve()
ROOTS=[ROOT/'outputs',ROOT/'evidence',ROOT/'formal_v1',ROOT.parent/'autodl-runs']
ANSI=re.compile(rb'\x1b\[[0-?]*[ -/]*[@-~]')
STEP=re.compile(rb'\(Runner pid=\d+\)\s*Step (\d+)\s*$')
MET=re.compile(rb'\(Runner pid=\d+\) ( *)([\w./%+-]+):\s*(.*?)\s*$')
NUM=re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')
def number(v):
 if isinstance(v,bool): return int(v)
 if isinstance(v,(int,float)) and math.isfinite(v):return v
 if isinstance(v,str) and NUM.fullmatch(v):
  x=float(v);return x if math.isfinite(x) else None
 return None
def flatten(d,prefix=''):
 out={}
 for k,v in d.items():
  # restrict key syntax and never publish text / identifiers / lists
  if not isinstance(k,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_./%+-]{0,80}',k):continue
  k=prefix+k
  if isinstance(v,dict):out.update(flatten(v,k+'.'))
  else:
   n=number(v)
   if n is not None:out[k]=n
 return out
def alias(p):
 return ('project/'+str(p.relative_to(ROOT))) if p.is_relative_to(ROOT) else ('autodl-runs/'+str(p.relative_to(ROOTS[-1])))
def emit(p,kind,rows,sha,size,lines,errors):
 print(json.dumps(dict(source=alias(p),kind=kind,bytes=size,sha256=sha,lines=lines,malformed=errors,mtime_utc=datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat(),rows=rows),allow_nan=False,separators=(',',':')),flush=True)
def parse(p,kind):
 h=hashlib.sha256(); size=lines=errors=0; rows=[]; agg={}; step=None; active=None; parents=[]
 with p.open('rb') as f:
  for raw in f:
   h.update(raw);size+=len(raw);lines+=1
   if kind=='stdout':
    if b'(Runner pid=' in raw:
     line=ANSI.sub(b'',raw).split(b'\r')[-1].strip(b'\n')
     # Prefix may be preceded by progress bar characters, regex search.
     m=STEP.search(line)
     if m:
      if active and len(active)>1:rows.append(active)
      active={'step':int(m[1])};parents=[];continue
     m=MET.search(line)
     if active is not None and m:
      indent=len(m[1]);key=m[2].decode();val=m[3].decode(errors='replace')
      while parents and parents[-1][0]>=indent:parents.pop()
      if not val:parents.append((indent,key));continue
      n=number(val)
      if n is not None:active['.'.join([x[1] for x in parents]+[key])]=n
    if b"{'loss':" in raw or b"{'eval_loss':" in raw:
     for m in re.finditer(rb"\{'(?:loss|eval_loss)':[^{}\n]*\}",raw):
      try:
       d=flatten(ast.literal_eval(m[0].decode()));
       if 'epoch' in d:rows.append({'sft_epoch':d.pop('epoch'),**d})
      except Exception:errors+=1
   elif kind=='trainer_state':
    continue
   else:
    try:d=json.loads(raw)
    except Exception:errors+=1;continue
    if not isinstance(d,dict):errors+=1;continue
    if kind=='rollout':
     s=d.get('step')
     if not isinstance(s,int):continue
     a=agg.setdefault(s,{'count':0,'sums':collections.defaultdict(float),'counts':collections.Counter()});a['count']+=1
     for k in ('correct','reward','crops','gen_tokens','policy_tokens','proc_tokens','excluded','last_round_grounding'):
      n=number(d.get(k))
      if n is not None:a['sums'][k]+=n;a['counts'][k]+=1
    elif kind=='updates':
     # Call numbers are logged update-call identifiers, not assumed runner steps.
     d={k:v for k,v in d.items() if k not in ('qids','uid','qid','groups')}
     rows.append(flatten(d))
    else:rows.append(flatten(d))
 if active and len(active)>1:rows.append(active)
 if kind=='rollout':
  for s,a in sorted(agg.items()):
   rows.append({'step':s,'rollout_count':a['count'],**{k+'_mean':v/a['counts'][k] for k,v in a['sums'].items()},**{k+'_n':v for k,v in a['counts'].items()}})
 if kind=='trainer_state':
  d=json.loads(p.read_bytes());rows=[flatten(x) for x in d.get('log_history',[]) if isinstance(x,dict)]
 emit(p,kind,rows,h.hexdigest(),size,lines,errors)
files={}
for root in ROOTS:
 if not root.exists():continue
 for p in root.rglob('*'):
  if not p.is_file() or p.is_symlink():continue
  if 'aerialdojo' in str(p).lower() or 'webagent' in str(p).lower():continue
  name=p.name.lower();kind=None
  if name=='trainer_log.jsonl':kind='trainer_log'
  elif name=='trainer_state.json' and not p.parent.name.startswith('checkpoint-'):kind='trainer_state'
  elif name in ('updates.jsonl','updates_rank0.jsonl','updates_rank1.jsonl'):kind='updates'
  elif name=='rollouts.jsonl' or (root==ROOT/'outputs' and name.endswith('_rollouts.jsonl')):kind='rollout'
  elif name.endswith('.log') and (root==ROOT/'outputs' or re.search(r'train|grpo|dapo|sapo|dtpo|gspo|runner|sft|tree|b4|k8|po_',name)):kind='stdout'
  if kind:files[p]=kind
# newest first, then oldest; send core numeric logs early; stdout last
for p,kind in sorted(files.items(),key=lambda x:(x[1]=='stdout',x[1]=='rollout',-x[0].stat().st_mtime)):
 try:parse(p,kind)
 except Exception as e: print(json.dumps({'source':alias(p),'kind':kind,'error':type(e).__name__}),flush=True)
