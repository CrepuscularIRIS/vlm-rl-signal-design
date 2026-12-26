import json,hashlib
from pathlib import Path
from PIL import Image
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
U={}
for l in open('requests.jsonl'):
 r=json.loads(l);u=r['uid']
 U.setdefault(u,{})[0]=r['root'],r['rootview'],r['exact'],r['family']
 U[u][r['rep'],r['k']]=r['box'],r['view']
def sha(x):return hashlib.sha256(x).hexdigest()
def check(item):
 u,arr=item
 root,_,p,h=arr[0]
 if not p:return []
 assert sha(Path(p).read_bytes())==h
 im=Image.open(p).convert('RGB')
 assert tuple(root[2:])==im.size
 rows=[]
 for key,(box,view,*_) in arr.items():
  size,hashval=view
  x=im.crop(box)
  test=x.resize(size,Image.Resampling.LANCZOS)
  ok=sha(test.tobytes())==hashval
  if not ok:
   for k in [3,2,0,4,5]:
    test=x.resize(size,k)
    if sha(test.tobytes())==hashval:ok=True;break
  if ok:
   loc=Path('views')/(hashval+'.jpg')
   test.thumbnail((500,360))
   if not loc.exists():test.save(loc,quality=89)
  rows.append([u,key,ok,hashval])
 return rows
Path('views').mkdir(exist_ok=True)
with ThreadPoolExecutor(4) as e:rows=sum(e.map(check,U.items()),[])
print('verified',Counter((k==0,v) for _,k,v,h in rows))
Path('verified.json').write_text(json.dumps(rows))
