import os,sys,json,hashlib
from pathlib import Path
os.environ["CAPTION_MAX_CROPS"]="5"
root=Path(__file__).resolve().parents[2]
home=Path('DATA_ROOT/icml/choice_kernel_20261222')
fv=root/'obs/src/formal_v1'
sys.path[:0]=[str(fv/'ref'),str(fv/'code_grpo'),str(fv)]
import caption_env as ce, reward_caption as rw
def sha(x):return hashlib.sha256(x).hexdigest()
def groups():
    groups=sorted([g for f in (home/'panel').glob('panel?.jsonl') for g in map(json.loads,f.open()) if g['step']==9],key=lambda g:sha(g['q'].encode()))
    assert len(groups)==len({g['fam'] for g in groups})==105
    paths=json.loads((home/'sources.json').read_text())
    for i,g in enumerate(groups):
        a=int(sha(('sp1:'+g['q']).encode())[:8],16)%8
        r=g['rows'][a]
        yield dict(i=i,q=g['q'],fam=g['fam'],src=g['src'],path=paths[g['fam']],head=g['head'],tail=g['tail'],a=a,box=g['box'][a],req=r['req'],b=min(r['b']))
def labels():
    import pyarrow.parquet as pq
    table=root/'ideaspark_run/condition-continue-credit/gold_continue_20261214/train.parquet'
    return {r['uid']:r for r in pq.read_table(table).to_pylist()}
def init(g):
    return '<|im_start|>system\n'+ce.proto.SYSTEM+'<|im_end|>\n<|im_start|>user\n'+g['head']+'\n<|vision_start|><|image_pad|><|vision_end|>'+g['tail']+'<|im_end|>\n<|im_start|>assistant\n'
if __name__=='__main__':
    from tokenizers import Tokenizer
    t=Tokenizer.from_file(str(home/'model/tokenizer.json'))
    pool=labels()
    from collections import Counter
    stat=Counter()
    for g in groups():
        lab=pool[g['q']]
        text=t.decode(g['req'],skip_special_tokens=False)
        if g['i']==0:print(repr(text),repr(t.decode(g['req'][:8],skip_special_tokens=False)),repr(t.decode(g['req'][:g['b']],skip_special_tokens=False)))
        stat[(lab['env_head']==g['head'],lab['env_tail']==g['tail'],lab['system']==ce.proto.SYSTEM,sha(Path(g['path']).read_bytes())==g['fam'],lab['reward_model']['group'])]+=1
        env=ce.CropEnv(g['path'])
        act=ce.proto.parse_step(text.replace('<|im_end|>','').strip())
        assert env.step(act) and list(env.boxes[-1])==g['box']
        assert text.startswith('<think>\nStep 1 | locate\n')
    print(stat)
