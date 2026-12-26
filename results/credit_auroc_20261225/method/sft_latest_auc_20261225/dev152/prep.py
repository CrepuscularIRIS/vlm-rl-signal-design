from project import *
O=E=out
from PIL import Image
bank=json.loads((E/'bank.json').read_text())
acts=json.loads((E/'actions.json').read_text())
slots=list(map(json.loads,(E/'slots.jsonl').open()))
def rows(i,tag):
 a=panel[i]; env,q,t,rec=build(a); c=cases[a['uid']]
 init=c['trajectory']['initial_prompt']
 bridge=t['text']+receipt(rec,False)
 slot=slots[i*16]
 assert sha((init+bridge).encode())==slot['text_sha'] and sha(env.images[0].tobytes())==slot['overview_sha'] and sha(env.images[1].tobytes())==slot['img_sha']
 row=acts[tag][i];assert row['uid']==a['uid']
 out=[]
 for j,z in enumerate(row['real']):
    if not z['key'].startswith('crop:'):continue
    h=row['ids'][z['key']];v=bank[h]
    e,r=execute(env,v['action']);assert pid(v['text'],e.images)==h and list(e.boxes[-1])==z['box']
    assert v['text'].startswith(init+bridge)
    clean=v['text'][len(init+bridge):].split('<|im_end|>')[0]
    out.append((j,z['text'],clean,receipt(r,False),e.images[-1],h))
 im=env.images[1];low=im.resize(tuple(max(1,d//16) for d in im.size),Image.Resampling.BOX).resize(im.size,Image.Resampling.BILINEAR)
 return init,bridge,env.images,low,out,c['case']
