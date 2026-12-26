if __name__=='__main__':
    from panel import *
    import time
    start=time.monotonic()
    from vllm import LLM
    rank=int(sys.argv[1])
    print("loading",rank,time.monotonic()-start)
    engine=LLM(model=str(home/'model'),dtype='bfloat16',max_model_len=16384,
       max_num_seqs=48,max_num_batched_tokens=8192,gpu_memory_utilization=0.76,
       enable_prefix_caching=True,enforce_eager=True,limit_mm_per_prompt={'image':6,'video':0},
       generation_config="vllm",seed=20261222)
    print("loaded",rank,time.monotonic()-start)
    for _ in range(600):
        if Path('ready').exists():break
        time.sleep(1)
    else:raise TimeoutError
    from sample import run
    run(engine,rank)
