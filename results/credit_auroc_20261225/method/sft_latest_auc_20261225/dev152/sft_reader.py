"""Common frozen SFT reader for real-world replays. No access to answer keys during inference."""
from project import *
anchors=panel
outdir=out
from pathlib import Path
import os
def stream(bank,part):
    for j,(h,b) in enumerate(bank.items()):
        if part>=0 and j%2!=part:continue
        if (outdir/'reads'/f'{h}.json').exists():continue
        if 'prev' not in locals() or prev!=b['i']:
            prev=b['i']
            env,*_=build(anchors[prev])
        e=execute(env,b['action'])[0] if b['action'] else env
        assert h==pid(b['text'],e.images) and e.available==b['available']
        text,images=project(b['text'],e.images)
        yield h,b,dict(prompt=text,multi_modal_data={'image':images})
def run(part):
    from vllm import LLM,SamplingParams
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    engine=LLM(model=MODEL['sft'],dtype='bfloat16',max_model_len=16384,max_num_seqs=96,
          gpu_memory_utilization=.76,max_num_batched_tokens=24576,enforce_eager=False,
          limit_mm_per_prompt={'image':3,'video':0},enable_prefix_caching=True,generation_config='vllm',seed=20261222)
    bank=json.loads((outdir/'bank.json').read_text())
    (outdir/'reads').mkdir(exist_ok=True)
    stream1=stream(bank,part)
    import itertools
    n=0
    while batch:=list(itertools.islice(stream1,24)):
        params=[SamplingParams(seed=b['seed'],n=4,temperature=.7,top_p=1.,max_tokens=640,top_k=-1)for h,b,x in batch]
        out=engine.generate([x for h,b,x in batch],params,use_tqdm=False)
        for (h,b,_),o in zip(batch,out,strict=True):
            assert len(o.outputs)==4 and {v.index for v in o.outputs}==set(range(4))
            rows=[dict(raw=v.text,token_ids=list(v.token_ids),finish=v.finish_reason) for v in sorted(o.outputs,key=lambda v:v.index)]
            path=outdir/'reads'/f'{h}.json'
            temp=path.with_suffix('.tmp')
            write(temp,dict(input_sha=h,seed=b['seed'],answers=rows))
            temp.replace(path)
            n+=1
        print('completed',n,'states',flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
