from pathlib import Path
import json,gzip,hashlib,re
D=Path('../action_likelihood_20261221')
def latest_text(text):
 pat='<|vision_start|><|image_pad|><|vision_end|>'
 parts=text.split(pat)
 assert len(parts)>=3
 return parts[0]+pat+(''.join(parts[1:-1])+pat if len(parts)>2 else '')+parts[-1]
for t in ['S','B']:
 with gzip.open(t+'.jsonl.gz','wt') as out:
  for r in map(json.loads,gzip.open(D/(t+'.jsonl.gz'))):
   assert r['prompt'].count('<|image_pad|>')==len(r['sizes'])==r['k']>=2
   assert r['post'].count('<|image_pad|>')==r['k']+1
   for k in ['prompt','post']:
    r[k]=latest_text(r[k]);assert r[k].count('<|image_pad|>')==2
   r.pop('n',None);print(json.dumps(r),file=out)
s=(D/'run.py').read_text().replace('from common import *','import sys\nsys.path.insert(0,"../action_likelihood_20261221")\nfrom common import *').replace('ims=images(r);','ims=images(r);ims=[ims[0],ims[-1]];').replace('images=ims+[post]','images=[ims[0],post]').replace("   result[name]=logits[0,label", """   result[name+'_logits']=logits[0,label['options']].tolist()
   result['target']=label['target']
   result[name+'_vocab']=logits[0].log_softmax(0)[label['options'][label['target']]].item()
   result[name]=logits[0,label""")
Path('run.py').write_text(s)
