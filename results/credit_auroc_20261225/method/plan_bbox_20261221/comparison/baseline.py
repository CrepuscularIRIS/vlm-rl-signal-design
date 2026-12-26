import sys
from pathlib import Path
L=Path(__file__).resolve().parent
sys.path.insert(0,str(L.parent))
from data import *
f=D/'sft_a51_behavior_audit_20261205/natural_B11.jsonl.gz'
assert sha(f.read_bytes())=='fde08efbf63b41df64c3729e63a8750dc5e39bfb14132b0e53c80bec63ad9d29'
db={m:{} for m in ['SFT','SFTGRPO','A51']}
for r in map(json.loads,gzip.open(f)):
 m=r['model'];u=r['uid']
 if u in panel:
  assert u not in db[m] and r['images']==[panel[u]['src']] and r['gt']==panel[u]['gt']
  db[m][u]=r
assert all(set(g)==set(panel) for g in db.values())
def cap(r):
 if not r['n_crops']:return '(no crop)'
 return r['turns'][0]['parsed']['caption']
if __name__=='__main__':
 t='\n'.join(f"{i+1} {cap(db['SFT'][u])}" for i,u in enumerate(sample))
 (L/'text.txt').write_text(t+'\n');print(t)
