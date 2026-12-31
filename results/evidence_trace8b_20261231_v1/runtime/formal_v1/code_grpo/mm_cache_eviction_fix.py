"""Request-local snapshot for processor-only vLLM 0.11 cache.

Disable IPC metadata-only cache in this single-process TP1 engine. Keep full
processor outputs locally. Snapshot hits before inserting any misses, so a hit
that is evicted during the same request can be restored without reprocessing,
without losing or changing its tensor/prompt update. No engine package edits.
"""
import os
class RequestCache:
    def __init__(self, cache, hashes):
        self.cache=cache
        self.snapshot={}
        for keys in hashes.values():
            for key in keys:
                if cache.is_cached_item(key):
                    x=cache._cache.cache[key]
                    self.snapshot[key]=(x.item,x.prompt_updates)
        self.recovered=0
    def is_cached(self,hashes):return [k in self.snapshot for k in hashes]
    def get_and_update_item(self,item,key):
        if item is None:
            if not self.cache.is_cached_item(key):self.recovered+=1
            item=self.snapshot[key]
        return self.cache.get_and_update_item(item,key)
def install():
    from vllm.multimodal import cache as c
    from vllm.multimodal.processing import BaseMultiModalProcessor as P
    if getattr(P,"_caption_eviction_fixed",False):return
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")=="0"
    c._enable_ipc_cache=lambda config:False
    original=P._merge_mm_kwargs
    def merge(self,cache,mm_hashes,mm_missing_kwargs,mm_missing_prompt_updates):
        assert isinstance(cache,c.MultiModalProcessorOnlyCache),type(cache)
        proxy=RequestCache(cache,mm_hashes)
        out=original(self,proxy,mm_hashes,mm_missing_kwargs,mm_missing_prompt_updates)
        if proxy.recovered:print(f"[mm-cache-fix] recovered {proxy.recovered} intra-request evicted hits",flush=True)
        return out
    P._merge_mm_kwargs=merge;P._caption_eviction_fixed=True
    print("[mm-cache-fix] processor-only cache + request hit snapshot enabled",flush=True)
