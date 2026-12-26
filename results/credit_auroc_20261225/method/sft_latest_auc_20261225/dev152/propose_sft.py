from project import *
D=out
import os
def done(tag,i):
    return D/'proposals'/f'{tag}-{i:03}.json'
def main(tag):
    from vllm import LLM,SamplingParams
    assert tag in ['sft'] and len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    planned=list(map(json.loads,(D/'slots.jsonl').open()))
    assert len(planned)==2432
    (D/'proposals').mkdir(exist_ok=True)
    ids=[i for i in range(len(panel)) if not done(tag,i).exists()]
    if not ids:return
    assert native.MODEL[tag]==os.environ["SFT"]
    engine=LLM(model=native.MODEL[tag],dtype='bfloat16',max_model_len=16384,max_num_seqs=64,
          gpu_memory_utilization=.76,max_num_batched_tokens=8192,enforce_eager=False,
          limit_mm_per_prompt={'image':3,'video':0},enable_prefix_caching=True,generation_config='vllm',seed=20261222)
    for ix in range(0,len(ids),4):
        batch=ids[ix:ix+4]
        req=[];params=[];slots=[]
        for i in batch:
            native.anchors=[panel[i]]
            for j,(slot,p,ims) in enumerate(native.jobs()):
                r=planned[16*i+j]
                assert all(slot[k]==r[k]for k in slot if k not in ['i','seed'])
                assert r['seed']==int(sha(f"20261222/{i}/{r['side']}/{r['k']}".encode())[:7],16)
                req.append(dict(prompt=p,multi_modal_data={'image':ims}))
                params.append(SamplingParams(seed=r['seed'],temperature=.7,top_p=1.,max_tokens=640,top_k=-1))
                slots.append(r)
        res=engine.generate(req,params,use_tqdm=False)
        rows=[]
        for slot,o in zip(slots,res,strict=True):
            v=o.outputs[0]
            rows.append(dict(**slot,raw=v.text,token_ids=list(v.token_ids),finish=v.finish_reason))
        for i in batch:
            use=[r for r in rows if r['i']==i]
            assert len(use)==16
            f=done(tag,i);tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(use))
            tmp.replace(f)
        print(tag,batch[-1]+1,'/152',flush=True)
if __name__=='__main__':main(sys.argv[1])
