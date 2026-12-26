from common import *
from collections import Counter
d=panel();seen=Counter()
for row in map(json.loads,Path('draws.jsonl').open()):
 txt=tok.decode(row['ids'],skip_special_tokens=True).strip()
 assert row['ids'][:len(ins)]==ins and txt==row['text']
 uid=row['uid'];y,l,err=score_training(txt,pool[uid]['reward_model'],1,['original_image'],0,env.proto,compute_score,row['finish'])
 assert bool(l)==row['valid'] and int(y)==row['Y'] and row['error']==err
 seen[uid]+=int(l)
assert set(seen)=={r['uid'] for r in d}
print('REPLAY',len(seen),sum(seen.values()),Counter(seen.values()))
