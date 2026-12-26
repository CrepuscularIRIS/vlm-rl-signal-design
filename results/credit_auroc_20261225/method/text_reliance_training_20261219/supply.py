"""Eligibility ceilings only. The saved cost ledger does not include raw Captions."""
from pathlib import Path
import json,re,collections
import pyarrow.parquet as pq
root=Path('../../ideaspark_run/condition-continue-credit')
q=pq.read_table(root/'gold_continue_20261214/train.parquet',columns=['uid','extra_info','images']).to_pylist()
pool={x['uid']:x for x in q}
assert len(pool)==len(q)==13000
cols=set('green black white gray grey red orange purple silver brown pink blue yellow gold beige'.split())
def choices(x):
 return set(s.strip().lower() for s in re.findall(r'^(?:\([A-Z]\)|[A-Z]\.) *(.+)$',x['extra_info']['question'],re.M))
flags={k:len(choices(x)&cols) for k,x in pool.items()}
ledger=next((root/'sg51_mentor_20261219/raw/formal_v1_grpo').glob('signed*/cost_rollouts.jsonl'))
groups=collections.defaultdict(list)
for x in map(json.loads,ledger.open()):
 groups[x['step'],x['qid']].append((x['Y'],x['C']>=2 and x['terminal']=='answer' and not x['excluded'],x['kind']))
assert collections.Counter(s for s,k in groups)=={**{s:256 for s in range(1,51)},51:192} and all(len(t)==8 for t in groups.values())
print('qid overlap',len(set(k for s,k in groups)&pool.keys()),'of',len(set(k for s,k in groups)))
assert all(k in pool for s,k in groups)
print('pool keys, groups',len(pool),len(groups),'per group 8')
print('ncolors threshold, eligible qids, groups with multi, multi trajectories, multi correct, multi wrong, mixed groups with multi, steps present, source counts')
for f in [0,2,3]:
 d={(s,k):g for (s,k),g in groups.items() if flags[k]>=f and len(pool[k]['images'])==1 and any(ok for y,ok,t in g)}
 arr=[y for g in d.values() for y,ok,t in g if ok]
 if f==3:
  print('examples',[(k,pool[k]['extra_info']['question'][:100]) for s,k in list(d)[:3]])
  print('with marker words',sum(bool(re.search(r'\b(?:box(?:es)?|outlines?|regions?|marked|bounding|borders?|framed)\b',pool[k]['extra_info']['question'],re.I)) for s,k in d))
 print(f,len(set(k for s,k in d)),len(d),len(arr),int(sum(arr)),int(len(arr)-sum(arr)),sum(0<sum(y for y,ok,t in g)<8 for g in d.values()),len(set(s for s,k in d)),collections.Counter(k.split(':')[1] for s,k in d))
print('by kind',collections.Counter(t for g in groups.values() for y,ok,t in g if ok))
print('parsed choice counts',collections.Counter(len(choices(x)) for x in q))

print('format by kind',collections.Counter((g[0][2],bool(choices(pool[k]))) for (s,k),g in groups.items()))
num=re.compile(r'^[+-]?[$€£¥]?\s*\d[\d,]*(?:\.\d+)?%?$')
for name,fn in [('3 numeric options',lambda a:sum(bool(num.fullmatch(v)) for v in a)>=3),('3 currency options',lambda a:sum(bool(num.fullmatch(v)) and any(z in v for z in '$€£¥') for v in a)>=3)]:
 part={k:g for (s,k),g in groups.items() if len(pool[k]['images'])==1 and any(ok for y,ok,t in g) and fn(choices(pool[k]))}
 print(name,len(part),collections.Counter(k.split(':')[1] for k in part),'eligible trajectories',sum(ok for g in part.values() for y,ok,t in g),'mixed groups',sum(0<sum(y for y,ok,t in g)<8 for g in part.values()))
 print([pool[k]['extra_info']['question'][:130] for k in list(part)[:2]])
