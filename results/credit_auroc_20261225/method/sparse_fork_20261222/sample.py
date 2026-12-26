from panel import *
from vllm import SamplingParams
import time,copy
from types import SimpleNamespace as NS

def receipt(r,last):
    return ("" if last==151645 else "<|im_end|>")+"\n<|im_start|>user\n"+r["head"]+"\n<|vision_start|><|image_pad|><|vision_end|>"+r["tail"]+"<|im_end|>\n<|im_start|>assistant\n"

def run(engine,rank):
    tok=engine.get_tokenizer()
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    dec=lambda a:tok.decode(a,skip_special_tokens=False)
    def apply(st,ids,finish):
        text=dec(ids).replace('<|im_end|>','').replace('<|endoftext|>','').strip()
        if finish=='length':
            st.end='length';return
        env=st.env
        try:
            p=ce.proto.parse_step(text)
            err=ce.proto.check_step(p,env.crops+1,env.crops,env.available,5)
        except (ValueError,TypeError,KeyError,IndexError):
            err=['parse']
        if err:
            st.end='invalid';return
        if p['kind']=='answer':
            st.end='answer';st.answer=text;return
        r=env.step(p)
        if not r:st.end='invalid';return
        st.prompt+=ids+enc(receipt(r,ids[-1]))
        st.keys.append(st.g['fam']+'-'+str(env.boxes[-1]))
        st.pre=enc('<think>\nStep 6 | commit\n') if env.remaining==0 else []
    def states(g):
        env=ce.CropEnv(g['path'])
        assert dec(g['req'][:8])=='<think>\nStep 1 | locate\n'
        base=enc(init(g))
        for mode,pre in [('B',[]),('P',g['req'][:g['b']]),('H',g['req'][:8])]:
            for rep in range(3):
                e=copy.copy(env)
                e.boxes=env.boxes.copy(); e.available=env.available.copy(); e.images=env.images.copy()
                st=NS(g=g,env=e,prompt=base.copy(),pre=pre,mode=mode,rep=rep,end='',answer='',keys=[g['fam']],trace=[])
                if mode=='B':
                    apply(st,g['req'],'stop')
                    assert not st.end and list(e.boxes[-1])==g['box']
                yield st
    todo=[g for g in groups() if g['i']%2==rank]
    file=Path(f'receipts/out{rank}.jsonl')
    seen=set()
    if file.exists():
        for r in map(json.loads,file.open()):seen.add((r['i'],r['mode'],r['rep']))
    todo=[g for g in todo if sum(x[0]==g['i'] for x in seen)<9]
    for start in range(0,len(todo),5):
        tic=time.monotonic()
        items=[st for g in todo[start:start+5] for st in states(g) if (g['i'],st.mode,st.rep) not in seen]
        active=items.copy()
        for rd in range(6):
            if not active:break
            tic2=time.monotonic()
            reqs=[];sps=[]
            for st in active:
                a=st.prompt+st.pre
                assert a.count(151655)==len(st.env.images)==len(st.keys)
                reqs.append(dict(prompt_token_ids=a,multi_modal_data={'image':st.env.images.copy()},multi_modal_uuids={'image':st.keys.copy()}))
                seed=22000000+st.g['i']*1000+'HPB'.index(st.mode)*100+st.rep*10+rd
                sps.append(SamplingParams(seed=seed,temperature=.7,top_p=1.,top_k=-1,max_tokens=640-len(st.pre),detokenize=False,logit_bias={151655:-100.}))
            outs=engine.generate(reqs,sps,use_tqdm=False)
            for st,out,sp in zip(active,outs,sps,strict=True):
                o=out.outputs[0];ids=list(o.token_ids)
                p=out.prompt_token_ids
                assert p.count(151655)==sum(im.width*im.height//1024 for im in st.env.images)
                assert p[-len(st.pre):]==st.pre if st.pre else True
                st.trace.append(dict(seed=sp.seed,ids=ids,prefix=len(st.pre),tokens=len(p),cached=getattr(out,'num_cached_tokens',None),finish=o.finish_reason))
                apply(st,st.pre+ids,o.finish_reason)
            print('round',start,rd,len(active),round(time.monotonic()-tic2,2),sum(len(o.outputs[0].token_ids) for o in outs),[st.end for st in active].count('invalid'),flush=True)
            active=[s for s in active if not s.end]
        assert not active
        with file.open('a') as f:
            for st in items:
                print(json.dumps(dict(i=st.g['i'],q=st.g['q'],mode=st.mode,rep=st.rep,terminal=st.end,answer=st.answer,boxes=st.env.boxes[1:],trace=st.trace)),file=f)
        print('batch',start,len(items),round(time.monotonic()-tic,2),flush=True)
        if start==0:assert sum(s.end=='answer' for s in items)>=.7*len(items)
        del items,reqs,outs,st
