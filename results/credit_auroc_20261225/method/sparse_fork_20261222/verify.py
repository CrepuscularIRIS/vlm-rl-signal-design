"""Offline replay of sampled tokens, raw prompt length/grid, all boxes and final scores."""
import csv,copy,ast,collections
from panel import *
from tokenizers import Tokenizer
from types import SimpleNamespace as NS

def replay(partial=False):
    code=(fv/'code_grpo/easyr1_caption.py').read_text()
    node=next(n for n in ast.parse(code).body if getattr(n,'name','')=='receipt_chunk')
    ns={}
    exec(ast.get_source_segment(code,node),ns)
    t=Tokenizer.from_file(str(home/'model/tokenizer.json'))
    dummy=NS(tokenizer=NS(convert_tokens_to_ids=t.token_to_id))
    enc=lambda s:t.encode(s,add_special_tokens=False).ids
    dec=lambda a:t.decode(a,skip_special_tokens=False)
    labs=labels()
    old={g['q']:g for f in (home/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open()) if g['step']==9}
    live={}
    for rank in range(2):
        p=Path(f'receipts/out{rank}.jsonl')
        if not p.exists() and partial:continue
        for r in map(json.loads,p.open()):
            key=r['i'],r['mode'],r['rep']
            assert key not in live and r['i']%2==rank
            live[key]=r
    print('records',len(live))
    if not partial:assert len(live)==945
    records=[]; seeds=set()
    for g in groups():
        i=g['i']
        if (i,'H',0) not in live:continue
        case=labs[g['q']]
        assert sha(Path(g['path']).read_bytes())==g['fam']
        assert (case['env_head'],case['env_tail'],case['system'])==(g['head'],g['tail'],ce.proto.SYSTEM)
        base=ce.CropEnv(g['path'])
        for mode in 'HPB':
            for rep in range(3):
                r=live[i,mode,rep]
                assert r['q']==g['q']
                env=copy.copy(base)
                env.boxes=base.boxes.copy();env.available=base.available.copy();env.images=base.images.copy()
                trace=r['trace']; answer=''
                prompt=enc(init(g))
                first=None
                for j in range(len(trace)+int(mode=='B')):
                    if mode=='B' and j==0:
                        ids=g['req'];finish='stop'
                    else:
                        row=trace[j-int(mode=='B')]
                        assert row['seed'] not in seeds
                        seeds.add(row['seed'])
                        pre=(g['req'][:8 if mode=='H' else g['b']] if j==0 else enc('<think>\nStep 6 | commit\n') if j==5 else [])
                        assert len(pre)==row['prefix']
                        assert len(prompt)+len(pre)+sum(im.width*im.height//1024-1 for im in env.images)==row['tokens']
                        ids=pre+row['ids'];finish=row['finish']
                        assert len(ids)<=640
                    text=dec(ids).replace('<|im_end|>','').replace('<|endoftext|>','').strip()
                    if finish=='length':end='length';break
                    try:
                        a=ce.proto.parse_step(text)
                        err=ce.proto.check_step(a,j+1,j,env.available,5)
                    except (ValueError,TypeError,IndexError,KeyError):
                        err=['parse']
                    if err:end='invalid';break
                    if a['kind']=='answer':
                        end='answer';answer=text;break
                    rec=env.step(a)
                    if not rec:end='invalid';break
                    if j==0:first=a['caption']
                    prompt+=ids+enc(ns['receipt_chunk'](dummy,rec,ids[-1]))
                else:raise AssertionError(r)
                assert end==r['terminal'] and answer==r['answer']
                assert r['boxes']==[list(b) for b in env.boxes[1:]] and len(r['boxes'])<=5
                if mode=='B':assert r['boxes'][0]==g['box']
                y=rw.compute_score([dict(reward_model=case['reward_model'],response=answer)])[0]
                assert y in (0,1)
                records.append(dict(i=i,q=g['q'],src=g['src'],fam=g['fam'],mode=mode,rep=rep,anchor=g['a'],
                  old=int(old[g['q']]['y'][g['a']]),Y=int(y),end=end,n=len(r['boxes']),
                  tokens=sum(len(z['ids']) for z in trace),input=sum(z['tokens'] for z in trace),
                  cached=sum(z['cached'] or 0 for z in trace),boxsame=int(bool(r['boxes']) and r['boxes'][0]==g['box']),
                  capsame=int(first==ce.proto.parse_step(dec(g['req']).replace('<|im_end|>','').strip())['caption'])))
    print(len(records),len(seeds),collections.Counter((r['mode'],r['end']) for r in records))
    if not partial:
        with open('receipts/rows.csv','w') as f:
            w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
if __name__=='__main__':replay('--partial' in sys.argv)
