"""A repeated temporal coordinate belongs to one image, not to packed samples."""
import torch
from transformers.masking_utils import create_causal_mask
from transformers import AutoConfig
import os
cfg=AutoConfig.from_pretrained(os.environ['MODEL']).text_config
cfg._attn_implementation='sdpa'
x=torch.tensor([[0,1,2,2,2,2,3,4]])
def mask(explicit):
    a=create_causal_mask(config=cfg,input_embeds=torch.zeros(1,8,4),
                cache_position=torch.arange(8),past_key_values=None,
                attention_mask=torch.ones_like(x) if explicit else None,position_ids=x)
    return torch.ones(8,8,dtype=torch.bool).tril() if a is None else a[0,0]
for explicit in [False,True]:
    m=mask(explicit)
    print('explicit',explicit,'last query attends to',m[-1].nonzero().flatten().tolist())
    assert bool(m[-1].all())==explicit
