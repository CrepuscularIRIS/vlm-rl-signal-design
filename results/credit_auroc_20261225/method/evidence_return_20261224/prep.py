from pathlib import Path
import sys,json,hashlib
O=Path(__file__).resolve().parent
R=O.parents[1]; C=R/'ideaspark_run/condition-continue-credit'
E=C/'behavior_testbed/next_action_20261222/expand152'
sys.path.insert(0,str(E))
from replay_bank import panel,build,cases,execute,receipt,pid,MODEL
from native import sha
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
if __name__=='__main__':
 print('bank',len(bank),len(panel))
 for tag in ['b51','a51']:
    for i in [0,1,2,3,4]:
        a,b,im,lo,x,c=rows(i,tag)
        print(tag,i,len(x),c['answer'],list(c['choices'] or {}))
