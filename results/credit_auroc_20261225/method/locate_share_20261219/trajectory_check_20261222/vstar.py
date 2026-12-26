from siblings import S,P,y,cap
from PIL import Image
from hashlib import sha256
from pathlib import Path
import json
u='vstar:86'
r,s=S[u,0],S[u,7]
assert r['prefix']==s['prefix'] and r['natural_prefix']==s['natural_prefix']
a,b=r['turns'][0],s['turns'][0]
assert a['text'].split('<grounding>')[1]==b['text'].split('<grounding>')[1]
for key in ('receipt','image_size','box_abs','crops_remaining'):
 assert a[key]==b[key]
assert a['parsed']['behavior']==b['parsed']['behavior']
v=y[(y.uid==u)&y.rep.isin([0,7])]
assert v.M.nunique()==1 and v.G.nunique()==2
h=v.iloc[0].sha
path=Path(json.load(open(P.parent/'premise_audit_20261219/paths.json'))[h])
assert sha256(path.read_bytes()).hexdigest()==h
pic=Image.open(path).convert('RGB')
for j,box in enumerate([None]+cap[u+'/0']['boxes']):
 im=pic.crop(box) if box else pic.copy()
 im.thumbnail((550,380))
 im.save('vstar'+str(j)+'.jpg',quality=95)
