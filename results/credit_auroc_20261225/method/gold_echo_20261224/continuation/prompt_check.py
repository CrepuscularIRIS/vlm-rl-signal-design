import json,os,hashlib
from pathlib import Path
import cont
from cont import g,src
g.tok=g.Tokenizer.from_file(os.environ['SFT']+'/tokenizer.json')
g.enc=cont.enc
cont.mode='sft'
seen={};total=0
def dig(im):return g.sha(im.tobytes())
for i,a in enumerate(json.loads((src/'inputs.json').read_text())):
 rid=a['id']
 q=json.loads((src/'prop'/(rid+'.json')).read_text())['res']
 p,meta=g.reader(a,g.env(a),q)
 ref={k:r for k,r,_ in p}
 _,_,fam,keys,jobs=cont.state(i,a)
 assert keys==[m['key'] for m in meta]
 for k,(e,d,forced) in jobs.items():
    assert ref[k]['prompt_token_ids']==forced
    ims=ref[k]['multi_modal_data']['image']
    assert len(ims)==len(e.images)
    for b,v,u in zip(e.boxes,ims,e.images):
        key=fam+'-'+str(b);now=dig(u)
        assert v.size==u.size and dig(v)==now and seen.setdefault(key,now)==now
    total+=1
 if i%40==39:print('matched',i+1,total,flush=True)
print('ALL MATCH',total,len(seen))
