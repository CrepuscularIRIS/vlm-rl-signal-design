"""CPU-only functional test. Two synthetic images, two assistant turns, no downloaded weights.
Run standalone with transformers 5.10.2. Unpacked causal B=1, no padding. No training hook.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import transformers as hf
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, InternVLConfig, InternVLForConditionalGeneration
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as kernels
torch.manual_seed(51)
torch.set_num_threads(1)
turns = [(8, 12), (19, 24)]  # half-open assistant positions
ids = torch.tensor([[1,2,60,59,59,59,59,61,3,4,5,6,7,60,59,59,59,59,61,8,9,10,11,12]])

def tiny(ivl, backend):
    text = dict(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                head_dim=16, num_attention_heads=4, num_key_value_heads=2, use_cache=False,
                attention_dropout=0., pad_token_id=0, eos_token_id=62, bos_token_id=1)
    if ivl:
        v = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                 image_size=[32,32], patch_size=[8,8])
        cfg = InternVLConfig(text_config=dict(text,model_type='qwen3'),vision_config=v,
                             image_token_id=59, image_seq_length=4, downsample_ratio=.5, vision_feature_layer=-1)
        cls = InternVLForConditionalGeneration
    else:
        v = dict(hidden_size=32, out_hidden_size=64, depth=2, num_heads=4, intermediate_size=64,
                 deepstack_visual_indexes=[0], patch_size=8, temporal_patch_size=2, spatial_merge_size=2,
                 num_position_embeddings=16)
        text['rope_parameters']=dict(rope_type='default',rope_theta=5000000.,mrope_section=[2,3,3],mrope_interleaved=True)
        cfg = Qwen3VLConfig(text_config=text, vision_config=v, image_token_id=59, vision_start_token_id=60,
                            vision_end_token_id=61, video_token_id=58)
        cls = Qwen3VLForConditionalGeneration
    return cls._from_config(cfg, attn_implementation=backend).eval()

def stats(p,start):
    # [heads, query rows in turn, keys up to end of this turn]. Include masked zeros in std.
    z=p.sum(-1).clamp_min(1e-10)
    return torch.cat([x.mean(-1) for x in (p.amax(-1),p.std(-1,correction=0),
                     p[:,:,:start].sum(-1)/z,p[:,:,start:].sum(-1)/z)])

@torch.inference_mode()
def check(ivl):
    dense=tiny(ivl,'eager')
    fast=tiny(ivl,'sdpa')
    fast.load_state_dict(dense.state_dict())
    pixels=torch.randn(2,3,32,32) if ivl else torch.randn(32,2*3*8*8)
    def inputs(n):
        x=ids[:,:turns[n-1][1]]
        kw=dict(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
        if ivl:
            kw.update(pixel_values=pixels[:n])
        else:
            kw.update(pixel_values=pixels[:16*n], image_grid_thw=torch.tensor([[1,4,4]]*n),
                      mm_token_type_ids=x.eq(59).long())
        return kw
    references=[]
    for i,(s,e) in enumerate(turns):
        out=dense(**inputs(i+1),output_hidden_states=True,output_attentions=True)
        references.append((out.hidden_states[-1][0,e-1],torch.cat([stats(a[0,:,s:e,:e],s) for a in out.attentions])))
    # CPU test only. Capture already rotated Q and K in the language attention interface.
    sdpa=kernels['sdpa']
    blocks=[[] for _ in turns]
    selected=[]
    def observe(m,q,k,v,attention_mask=None,*args,**kwargs):
        if type(m).__name__ in ('Qwen3Attention','Qwen3VLTextAttention'):
            for i,(s,e) in enumerate(turns):
                # Recompute only assistant query rows. Use batched GQA in a production implementation.
                keys=k[0,:,:e].repeat_interleave(q.size(1)//k.size(1),0)
                score=q[0,:,s:e] @ keys.transpose(-2,-1) * m.scaling
                invalid=torch.arange(e)[None,:]>torch.arange(s,e)[:,None]
                p=score.masked_fill(invalid,-torch.inf).softmax(-1)
                blocks[i].append(stats(p,s))
        return sdpa(m,q,k,v,attention_mask,*args,**kwargs)
    def save(m,inputs,out):
        selected.append(out[0,[e-1 for s,e in turns]].clone())
    hook=fast.model.language_model.norm.register_forward_hook(save)
    kernels['sdpa']=observe
    try:
        fast(**inputs(2))
    finally:
        del kernels['sdpa']
        hook.remove()
    assert len(selected)==1
    for i,(hidden,feat) in enumerate(references):
        assert len(blocks[i])==2
        err_h=(selected[0][i]-hidden).abs().max().item()
        err_a=(torch.cat(blocks[i])-feat).abs().max().item()
        print(type(fast).__name__,i+1,'hidden max_abs',err_h,'attn summary max_abs',err_a)
        assert err_h < 1e-5 and err_a < 1e-5

if __name__=='__main__':
    print('CPU torch',torch.__version__,'transformers',hf.__version__)
    for ivl in (False,True):
        check(ivl)
