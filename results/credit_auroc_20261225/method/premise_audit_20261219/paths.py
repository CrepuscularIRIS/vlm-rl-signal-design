import json,hashlib,sys,collections,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
C=Path('../../ideaspark_run/condition-continue-credit')
G=C/'sg51_mentor_20261219/raw'
R=C/'depth_how_16_20261215_v1/history_condition_1216/b11_recovery'
B=json.load(open(G/'B51.json'))
Q={x['uid']:x for x in map(json.loads,open(next(G.glob('eval*/cases.jsonl'))))}
wanted={s:p for u,q in Q.items() for s,p in zip(B[u]['imgs'],q['images'],strict=True)}
paths=json.load(open('paths.json')) if Path('paths.json').exists() else {}
def report():
 print(len(wanted),len(paths),collections.Counter(x['benchmark'] for x in B.values() if not all(h in paths for h in x['imgs'])),flush=True)
 json.dump(paths,open('paths.json','w'))
 json.dump({s:f for s,f in wanted.items() if s not in paths},open('missing.json','w'))
def lookup(p):
 try:
  if p.is_file():
   h=hashlib.sha256(p.read_bytes()).hexdigest()
   if h in wanted:return h,str(p.resolve())
 except OSError:pass
def add(files):
 with ThreadPoolExecutor(6) as pool:
  for res in pool.map(lookup,files):
   if res: paths[res[0]]=res[1]
 report()
if __name__=='__main__':
 if sys.argv[1:]:
  add([p for d in sys.argv[1:] for p in Path(d).rglob('*') if p.suffix.lower() in ['.jpg','.png','.jpeg','.webp','.img'] or p.name in wanted])
 else:
  files=[Path(p) if p.startswith('/') else R/p for p in json.load(open(R/'allpaths.json')).values()]
  files+=[Path('DATA_ROOT/icml-benchmarks')/f.split('/benchmarks/')[1] for f in wanted.values() if '/benchmarks/' in f]
  files+=[Path('DATA_ROOT/fv1_vp/data')/Path(f).name for f in wanted.values() if 'VisualProbe_Hard' in f]
  add(files)
  for d in ['mmmu_pro','treebench','worldbench','mme_realworld_lite']: add(list((Path('DATA_ROOT/icml-benchmarks')/d/'images').glob('*')))
