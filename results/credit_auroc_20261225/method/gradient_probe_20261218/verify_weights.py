import os,json,torch
from safetensors import safe_open
from pathlib import Path
from transformers import AutoTokenizer
import collections
old=Path(os.environ['old']); new=Path(os.environ['model'])
tok=AutoTokenizer.from_pretrained(old)
q=Path(os.environ['q'])
for row in (q/'resume51/train_trace/rank0.jsonl').read_text().splitlines()[:4]:
    x=json.loads(row)
    print(tok.convert_ids_to_tokens(x['segments'][-1]['token_ids'][-14:]))
for f in ['tokenizer.json','chat_template.jinja','preprocessor_config.json']:
    assert (old/f).read_bytes()==(new/f).read_bytes()
files=sorted(old.parent.glob('model_world_size_*.pt'))
assert len(files)==4
shards=[torch.load(f,map_location='cpu',weights_only=False,mmap=True) for f in files]
seen=set()
for path in sorted(old.glob('*.safetensors')):
    with safe_open(path,framework='pt') as model:
        for name in model.keys():
            assert name not in seen
            seen.add(name)
            vals=[s[name] for s in shards]
            placement=vals[0].placements[0]
            parts=[v._local_tensor.bfloat16() for v in vals]
            if placement.is_shard():full=torch.cat(parts,dim=placement.dim)
            else:
                assert placement.is_replicate() and all(torch.equal(parts[0],v) for v in parts)
                full=parts[0]
            assert torch.equal(full,model.get_tensor(name)),name
print(len(seen),len(shards[0]),set(shards[0])-seen)
assert seen==set(shards[0]) or set(shards[0])-seen=={'lm_head.weight'} and all(torch.equal(s['lm_head.weight']._local_tensor,s['model.language_model.embed_tokens.weight']._local_tensor) for s in shards)
print('tensor validation passed')
