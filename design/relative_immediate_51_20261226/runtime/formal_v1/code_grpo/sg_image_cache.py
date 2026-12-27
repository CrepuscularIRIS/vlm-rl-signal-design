"""CPU-only, batch-local cache for the short-answer reader. No model or KV reuse."""
from collections import OrderedDict
from hashlib import sha256
import torch

class ImageCache:
    def __init__(self,processor,limit=256*1024**2):
        self.proc=processor
        self.limit=limit
        self.used=self.hits=self.misses=self.peak=0
        self.cache=OrderedDict()
    def get(self,im):
        assert im.mode=='RGB'
        key=(im.mode,im.size,sha256(im.tobytes()).digest())
        if key in self.cache:
            self.hits+=1
            self.cache.move_to_end(key)
            return self.cache[key][0]
        self.misses+=1
        r=self.proc(images=[im],return_tensors='pt')
        assert set(r)=={'pixel_values','image_grid_thw'}
        n=sum(x.nelement()*x.element_size() for x in r.values())
        if n<=self.limit:
            while self.used+n>self.limit:
                self.used-=self.cache.popitem(last=False)[1][1]
            self.cache[key]=(r,n)
            self.used+=n;self.peak=max(self.peak,self.used)
        return r
    def __call__(self,images):
        rows=[self.get(i) for i in images]
        return {k:torch.cat([r[k] for r in rows],0) for k in ('pixel_values','image_grid_thw')}
