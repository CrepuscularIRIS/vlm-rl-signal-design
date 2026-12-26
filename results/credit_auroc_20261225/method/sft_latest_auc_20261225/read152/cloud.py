from nine import *
from code_grpo.caption_env import CropEnv
from present import present
def stream2(rank):
 a=J('read152/panel.json')
 prev=-1
 for h,q in J('read152/bank.json').items():
    i=q['i']
    if i%4!=rank or Path('blind',h+'.json').exists():continue
    if prev!=i:
        prev=i;u=a[i];path=u['path']
        assert H(Path(path).read_bytes())==u['sha']
        e=CropEnv(path)
        e.images.append(present(e.full.crop(u['box'])));e.crops+=1
        e.boxes.append(u['box']);e.available.append('observation_1')
        assert [[list(im.size),H(im.tobytes())] for im in e.images]==u['ims']
        dig=''.join(str(im.size)+H(im.tobytes()) for im in e.images)
    t=copy.copy(e)
    for z in ['images','boxes','available']:setattr(t,z,list(getattr(e,z)))
    digest=dig
    if q['action']:
        r=t.step(q['action']);assert r is not None
        im=t.images[-1];digest+=str(im.size)+H(im.tobytes())
    assert H((q['text']+digest).encode())==h and t.available==q['available']
    atom='<|vision_start|><|image_pad|><|vision_end|>'
    seg=q['text'].split(atom)
    assert len(seg)==len(t.images)+1
    text=seg[0]+atom+''.join(seg[1:-1])+atom+seg[-1]
    assert text.count(atom)==2
    yield h,q,dict(prompt=text,multi_modal_data={'image':[t.images[0],t.images[-1]]})
def reader(rank):
 from vllm import LLM,SamplingParams
 if rank<0:
    for i in range(4):print(next(stream2(i))[0])
    return
 engine=LLM(model=os.environ['SFT'],dtype='bfloat16',max_model_len=16384,max_num_seqs=64,gpu_memory_utilization=.72,max_num_batched_tokens=16384,limit_mm_per_prompt={'image':3},enable_prefix_caching=True,generation_config='vllm',seed=20261222,disable_log_stats=True)
 stream=stream2(rank);count=0;tic=time.time()
 while batch:=list(itertools.islice(stream,24)):
    params=[SamplingParams(seed=q['seed'],n=4,temperature=.7,top_p=1.,max_tokens=640,top_k=-1)for h,q,x in batch]
    for (h,q,req),o in zip(batch,engine.generate([x for h,q,x in batch],params,use_tqdm=False),strict=True):
        assert len(o.outputs)==4
        rows=[dict(raw=v.text,token_ids=list(v.token_ids),finish=v.finish_reason) for v in sorted(o.outputs,key=lambda v:v.index)]
        save(Path('blind',h+'.json'),dict(input_sha=h,seed=q['seed'],answers=rows));count+=1
    print(rank,count,round(time.time()-tic,1))
if __name__=='__main__':reader(int(sys.argv[1]))
