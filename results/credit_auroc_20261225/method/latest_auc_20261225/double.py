"""Matched B16 replication with identical seeds. All 787 MC events including the 320 success windows."""
import gzip,hashlib,json,glob,os,sys,time,csv
from pathlib import Path
from collections import Counter
from view import ids_view
from tokenizers import Tokenizer
from lgpu import parse,env,sha
from reward_caption import judge
def dig(v):return sha(json.dumps(v,separators=(',',':')).encode())
def collapse(ids):
 return [x for j,x in enumerate(ids) if x!=151655 or j==0 or ids[j-1]!=x]
def sets():
 bank={r['uid']:r for r in json.load(open('panel.json'))}
 pre=json.load(open('bases.json'))
 sel={(a['uid'],int(a['rep']),int(a['k'])) for a in csv.DictReader(open('f4_scores.csv')) if int(a['mc'])==1}
 assert len(sel)==787
 for f in sorted(Path('records/expanded').glob('*.json')):
    a=json.load(open(f));u=a['uid']
    if u not in pre:continue
    q=bank[u];b=pre[u]
    items=[e for e in a['items'] if (u,e['rep'],e['k']) in sel]
    if not items:continue
    tfile=Path(os.environ['C'])/'soft_anchor_s2_independent_20261208/traces'/q['file']
    assert sha(tfile.read_bytes())==q['trace_sha']
    alltr=json.load(gzip.open(tfile))
    for rep in sorted({e['rep']for e in items}):
        t=alltr[rep]
        assert t['rep']==rep
        chosen=[e for e in items if e['rep']==rep]
        kmax=max(e['k'] for e in chosen)
        trace=dict(k=kmax,boxes=t['boxes'][1:kmax+1],views=t['snapshot']['views'][:kmax+1],path=b['path'])
        yield b,trace,t,chosen,q['gold']
def main():
 import random
 from itertools import islice
 path=os.environ['B16'];tok=Tokenizer.from_file(path+'/tokenizer.json')
 enc=lambda s:tok.encode(s,add_special_tokens=False).ids
 tic=time.monotonic()
 target=Path('double');target.mkdir(exist_ok=True)
 cpu=sys.argv[1]=='cpu'
 if not cpu:
    from vllm import LLM,SamplingParams
    eng=LLM(model=path,dtype='bfloat16',max_model_len=32768,max_num_seqs=80,max_num_batched_tokens=16384,gpu_memory_utilization=.79,limit_mm_per_prompt={'image':6,'video':0},enable_prefix_caching=True,disable_log_stats=True,seed=42,mm_processor_cache_gb=4,generation_config='vllm')
 blocks=list(sets());assert len(blocks)==246
 print('total',len(blocks))
 count=Counter()
 for j in range(0,len(blocks),4):
    out=target/(str(j)+'.json')
    if not cpu and out.exists():continue
    batch=[];labels=[]
    for b,trace,t,chosen,gold in blocks[j:j+4]:
        ec=env(trace);full=b['ids'][:];at=full.index(151655)
        raw=full[:at]+[151655]*(1+b['nt']-len(full))+full[at+1:]
        assert dig(raw)==b['state']
        for e in chosen:
            for side in ('pre','post'):
                k=e['k']-int(side=='pre')
                ids=raw+[x for seg,_ in t['segments'][:2*k] for x in seg]
                ims=ec.images[:k+1];h=enc(f'<think>\nStep {k+1} | commit\n')
                cut,pics,_=ids_view(ids,ims)
                answers=e['answers'][side]
                assert len(cut)==answers[0]['nt'] and k>=1
                assert len(ids)<32768-640
                for z in answers:
                    order=[('latest',cut,pics),('full',ids,ims)]
                    if z['seed']%2:order.reverse()
                    for arm,seq,images in order:
                        count[arm]+=1
                        inp=collapse(seq)+h
                        assert inp.count(151655)==len(images)
                        batch.append(dict(prompt_token_ids=inp,multi_modal_data={'image':images}))
                        labels.append((dict(arm=arm,uid=e['uid'],k=e['k'],rep=e['rep'],side=side,seed=z['seed'],images=len(images),nt=len(seq),id=e['id']),gold,k,h))
    if cpu:continue
    pars=[SamplingParams(temperature=.7,top_p=1.,top_k=-1,max_tokens=640-len(h),seed=v['seed'],detokenize=False,logit_bias={151655:-100}) for v,_,_,h in labels]
    records=[]
    for (v,gold,k,h),o in zip(labels,eng.generate(batch,pars,use_tqdm=False),strict=True):
        z=o.outputs[0]
        assert len(o.prompt_token_ids)==v['nt']+len(h)
        text=tok.decode(h+list(z.token_ids),skip_special_tokens=True).strip()
        p,err=parse(text,k,['original_image']+['observation_'+str(i+1) for i in range(k)])
        valid=not err and z.finish_reason!='length' and p.get('kind')=='answer'
        v.update(text=text,valid=valid,Y=int(valid and judge('G2',p.get('answer'),gold)),finish=z.finish_reason)
        records.append(v)
    invalid=sum(not z['valid'] for z in records)
    print(j,len(records),invalid,round(time.monotonic()-tic,1),flush=True)
    if invalid>.20*len(records):raise RuntimeError('format')
    out.with_suffix('.tmp').write_text(json.dumps(records));out.with_suffix('.tmp').replace(out)
 print(count)
if __name__=='__main__':main()
