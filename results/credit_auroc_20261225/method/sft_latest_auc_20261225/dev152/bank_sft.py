"""Build only the two evaluated policies' replays. Check pilot states byte for byte."""
from project import *
D=out
from prepare import decode,execute,receipt,pid,proto,build,cases,Tokenizer,MODEL,write
import shutil
tags=['sft']
def load_rows(tag,i):
    if False:return list(map(json.loads,(L/f'{tag}.jsonl').open()))[16*i:16*i+16]
    return json.loads((D/'proposals'/f'{tag}-{i:03}.json').read_text())
def make(n=152):
    slots=list(map(json.loads,(D/'slots.jsonl').open()))
    toks={tag:Tokenizer.from_file(MODEL[tag]+'/tokenizer.json')for tag in tags}
    actions={tag:[] for tag in tags}
    pilot_rows=json.loads((L/'actions.json').read_text())
    pilot_bank=json.loads((L/'bank.json').read_text())
    bank={}
    used=set()
    (D/'reads').mkdir(exist_ok=True)
    for i,a in enumerate(panel[:n]):
        if True:
            import time
            while not all((D/'proposals'/f'{t}-{i:03}.json').exists()for t in tags):
                if (D/'exit').exists() or any((D/f'{t}.exit').exists() and (D/f'{t}.exit').read_text().strip()!='0' for t in tags):
                    raise RuntimeError('missing proposal on exit')
                time.sleep(1)
        if i%10==0:print('family',i,flush=True)
        env,q,t,rec=build(a)
        base=cases[a['uid']]['trajectory']['initial_prompt']+t['text']
        def register(p=None):
            if p is None:
                e=env
                text=base+receipt(rec,True)
            else:
                e,r=execute(env,p)
                if r is None:return None,None
                assert e.crops==2
                neutral='<think>\nStep 2 | locate\nI inspect the selected region ['+p['source']+'].\n</think>\n<grounding>'+json.dumps(dict(bbox_2d=p['bbox'],source=p['source']))+'</grounding>'
                assert not proto.check_step(proto.parse_step(neutral),2,1,env.available,5)
                text=base+receipt(rec,False)+neutral+receipt(r,True)
            pre=f'<think>\nStep {len(e.images)} | commit\n'
            text+=pre
            assert text.count('<|image_pad|>')==len(e.images)
            h=pid(text,e.images)
            if h not in bank:
                seed=int(h[:7],16)
                while any(seed+j in used for j in range(4)):seed+=4
                used.update(range(seed,seed+4))
                b=dict(i=i,text=text,pre=pre,action=p,available=e.available,seed=seed)
                bank[h]=b
            else:assert bank[h]['i']==i
            return h,list(e.boxes[-1])
        stop,_=register()
        for tag in tags:
            row=dict(policy=tag,uid=a['uid'],prefix=a['prefix'],reader='4kSFT',protocol='v51-native',ids={'STOP':stop},real=[],control=[])
            for slot,z in zip(slots[16*i:16*i+16],load_rows(tag,i),strict=True):
                assert all(z[k]==v for k,v in slot.items())
                txt=decode(toks[tag],z)
                p=proto.parse_step(txt)
                errors=proto.check_step(p,2,1,env.available,5)
                if z['finish']!='stop':errors.append(z['finish'])
                act=dict(seen_box=z['seen_box'],text=txt,errors=errors,behavior=p.get('behavior'))
                kind='INVALID' if errors else 'STOP' if p['kind']=='answer' else 'crop'
                if kind=='crop':
                    prop=dict(source=p['source'],bbox=p['bbox'])
                    h,box=register(prop)
                    if h is None:
                        kind='INVALID'
                        act['errors']=['execution']
                    else:
                        kind='crop:'+h
                        act.update(**prop,box=box)
                        row['ids'][kind]=h
                act['key']=kind
                row[slot['side']].append(act)
            if False:assert row==pilot_rows[tag][i]
            actions[tag].append(row)
    print('unique',len(bank),'reused',sum(b['i']<5 for b in bank.values()),'seed collisions resolved',sum(b['seed']!=int(h[:7],16)for h,b in bank.items()))
    if n==152:
        write(D/'actions.json',actions)
        write(D/'bank.json',bank)

make()
