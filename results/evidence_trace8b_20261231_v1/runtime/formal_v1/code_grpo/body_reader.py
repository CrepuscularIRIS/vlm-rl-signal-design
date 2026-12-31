"""Read short answers with HF kernels from the exact same batch sync as vLLM."""
import importlib.util,sys,os,time
import torch

_MODEL=None
def build(weights):
    from accelerate import init_empty_weights
    from transformers import AutoConfig
    import transformers.models.qwen3_vl.modeling_qwen3_vl as q
    # Keep this instance independent of the actor's padding-free forward patches.
    name=q.__package__+'._bg_body'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,q.__file__)
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        spec.loader.exec_module(mod)
    cls=sys.modules[name].Qwen3VLForConditionalGeneration
    cfg=AutoConfig.from_pretrained(os.environ['MODEL'],local_files_only=True)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]),init_empty_weights(include_buffers=False):
        model=cls._from_config(cfg,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2')
    if 'lm_head.weight' not in weights:
        assert cfg.tie_word_embeddings
        weights['lm_head.weight']=weights['model.language_model.embed_tokens.weight']
    model.load_state_dict(weights,assign=True,strict=True)
    model.tie_weights()
    return model.requires_grad_(False).eval().cuda()

def install():
    from verl.workers.sharding_manager import FSDPVLLMShardingManager as Manager
    if getattr(Manager,'_bg_reader',False):return
    native=Manager._make_weight_iterator
    offload=Manager.offload_vllm
    def iterator(self,actor_weights):
        global _MODEL
        assert _MODEL is None
        weights={}
        for name,w in native(self,actor_weights):
            weights[name]=w.detach().to(device='cuda',dtype=torch.bfloat16,copy=True)
            yield name,w
        _MODEL=build(weights)
        print('[BG] HF body reader synchronized',len(weights),flush=True)
    def release(self):
        global _MODEL
        _MODEL=None
        torch.cuda.empty_cache()
        return offload(self)
    Manager._make_weight_iterator=iterator
    Manager.offload_vllm=release
    Manager._bg_reader=True

@torch.inference_mode()
def score(proc,images,grid,ids,body,*,cache=None):
    from caption_contracts import positions_for_sequence,grid_list
    assert _MODEL is not None
    if cache is None or any(im.mode != 'RGB' for im in images):
        f=proc.image_processor(images=images,return_tensors='pt')
    else:
        f=cache(images)
    assert f['image_grid_thw'].tolist()==grid_list(grid)
    pos=positions_for_sequence(proc,ids,grid,3).unsqueeze(1).cuda()
    x=torch.tensor([ids],device='cuda')
    idx=torch.arange(len(ids)-len(body)-1,len(ids)-1,device='cuda')
    logits=_MODEL(input_ids=x,attention_mask=torch.ones_like(x),position_ids=pos,
                  **{k:v.to('cuda') for k,v in f.items()},use_cache=False,logits_to_keep=idx).logits[0].float()
    v=logits.log_softmax(-1).gather(1,torch.tensor(body,device='cuda')[:,None]).mean()
    assert torch.isfinite(v)
    return v.item()
