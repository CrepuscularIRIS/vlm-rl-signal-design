import os,sys,json,time,hashlib
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoProcessor
import caption_env as env
from forced_answer import caption_zero_tail,prefix,score_training
from reward_caption import compute_score
from verl.utils.dataset import process_image
from vllm import LLM,SamplingParams
def main():
    model=os.environ['model']
    panel=json.load(open('panel.json'))
    pool={r['uid']:r for r in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
    proc=AutoProcessor.from_pretrained(model,local_files_only=True)
    tok=proc.tokenizer
    def enc(s):return tok.encode(s,add_special_tokens=False)
    ins=enc(prefix(1,'commit')+'\n')
    check=sys.argv[1]=='pre'
    def inputs(row):
        a=pool[row['uid']];src=a['images'][0]
        assert hashlib.sha256(Path(src).read_bytes()).hexdigest()==row['family']
        assert a['system']==env.proto.SYSTEM
        im=process_image(env.CropEnv(src).images[0],65536,2000000)
        def prompt(tail):
            msg=[dict(role='system',content=env.proto.SYSTEM),dict(role='user',content=[dict(type='text',text=a['env_head']+'\n'),dict(type='image'),dict(type='text',text=tail)])]
            return proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        if check:
            natural=proc(images=[im],text=[prompt(a['env_tail'])],add_special_tokens=False,return_tensors='pt')
            assert natural.input_ids.size(1)+len(enc(prefix(1)))==row['length']
        ids=enc(prompt(caption_zero_tail(a['env_tail'],env.proto)))+ins
        assert ids.count(proc.image_token_id)==1 and len(ids)+row['vis'][0]+640<32768
        return dict(prompt_token_ids=ids,multi_modal_data={'image':[im]})
    if check:
        for x in panel:inputs(x)
        print('PREFLIGHT',len(panel),flush=True);return
    assert len(panel)==64 and len({v['family'] for v in panel})==64
    tic=time.monotonic()
    engine=LLM(model=model,trust_remote_code=True,dtype='bfloat16',max_model_len=32768,tensor_parallel_size=1,gpu_memory_utilization=.75,max_num_batched_tokens=32768,max_num_seqs=64,limit_mm_per_prompt={'image':1},mm_processor_cache_gb=3,enable_prefix_caching=True,disable_log_stats=True,disable_custom_all_reduce=True,enforce_eager=True)
    try:
        with open('draws.tmp','w') as out:
            for j in range(0,64,8):
                prompts=[];ps=[];tags=[]
                for row in panel[j:j+8]:
                    uid=row['uid'];r=inputs(row)
                    for rep in range(8):
                        seed=int(hashlib.sha256(f'1218-F8-{uid}-{rep}'.encode()).hexdigest()[:7],16)
                        prompts.append(dict(prompt_token_ids=list(r['prompt_token_ids']),multi_modal_data=r['multi_modal_data']))
                        ps.append(SamplingParams(n=1,seed=seed,temperature=.7,top_p=1.,top_k=-1,max_tokens=640-len(ins),detokenize=False,logit_bias={int(proc.image_token_id):-100}))
                        tags.append((uid,rep,seed))
                outputs=engine.generate(prompts,ps,use_tqdm=False)
                for obj,(uid,rep,seed) in zip(outputs,tags,strict=True):
                    o=obj.outputs[0];ids=ins+list(o.token_ids)
                    txt=tok.decode(ids,skip_special_tokens=True).strip()
                    y,legal,err=score_training(txt,pool[uid]['reward_model'],1,['original_image'],0,env.proto,compute_score,o.finish_reason)
                    out.write(json.dumps(dict(uid=uid,rep=rep,seed=seed,Y=y,valid=bool(legal),error=err,finish=o.finish_reason,text=txt,ids=ids))+'\n')
                out.flush()
                print('progress',j+8,round(time.monotonic()-tic,1),flush=True)
        Path('draws.tmp').replace('draws.jsonl')
    finally:engine.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
