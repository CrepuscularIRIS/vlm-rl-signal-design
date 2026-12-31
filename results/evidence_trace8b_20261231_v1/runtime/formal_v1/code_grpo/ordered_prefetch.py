"""Opt-in exact existing dynamic microbatch-order prefetch (verified 4B)."""
from caption_contracts import recipe_features
class _Prefetcher:
    """CAPTION_MM_PREFETCH=N (threads; 0 = off): while the GPU runs micro-batch k, worker threads build the features of
    the next rows in data order. At most `window` finished-but-unconsumed rows are held (bounded memory). A row the
    forward needs before it was prefetched is computed synchronously, so ordering never blocks the forward."""

    def __init__(self, processor, rows, threads: int, window: int):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        self.proc, self.pool = processor, ThreadPoolExecutor(threads)
        self.slots, self.futures, self.lock = threading.Semaphore(window), {}, threading.Lock()
        self.stop = False
        self.hits = self.misses = 0
        self.wait_seconds = 0.0
        self.thread = threading.Thread(target=self._produce, args=(list(rows),), daemon=True)
        self.thread.start()

    def _produce(self, rows):
        for m in rows:
            self.slots.acquire()
            if self.stop:
                return
            with self.lock:
                self.futures[id(m)] = self.pool.submit(recipe_features, self.proc, m["_recipe"])

    def get(self, m):
        with self.lock:
            fut = self.futures.pop(id(m), None)
        import time
        t=time.perf_counter()
        if fut is None:
            self.misses+=1
            out=recipe_features(self.proc, m["_recipe"])
            self.wait_seconds+=time.perf_counter()-t
            return out
        self.hits+=1
        out = fut.result()
        self.wait_seconds+=time.perf_counter()-t
        self.slots.release()
        return out

    def close(self):
        self.stop = True
        self.slots.release()
        self.pool.shutdown(wait=False, cancel_futures=True)


def install_prefetch():
    """Wrap actor compute_log_prob / update_policy so each pass prefetches its rows' features (lazy mode only)."""
    import os
    from verl.workers.actor.dp_actor import DataParallelPPOActor as A
    threads = int(os.environ.get("CAPTION_MM_PREFETCH", "0"))
    if threads <= 0 or getattr(A, "_prefetch_patched", False):
        return
    window = int(os.environ.get("CAPTION_MM_PREFETCH_WINDOW", "32"))
    original_forward = A._forward_micro_batch
    import verl.workers.actor.dp_actor as dp
    import threading
    tls=threading.local()
    raw_dynamic=dp.prepare_dynamic_batch
    def planned_dynamic(data,*args,**kwargs):
        micro_batches,indices=raw_dynamic(data,*args,**kwargs)
        actor=getattr(tls,"actor",None)
        if actor is not None and getattr(actor,"_perf_ordered_prefetch",False):
            if actor._prefetcher is not None:
                finish(actor,actor._prefetcher)
            rows=data.non_tensor_batch.get("multi_modal_inputs")
            if rows is not None and len(rows) and isinstance(rows[0],dict) and "_recipe" in rows[0]:
                order=[i for part in indices for i in part]
                assert len(order)==len(rows) and len(set(order))==len(rows)
                actor._prefetcher=_Prefetcher(actor._lazy_processor,[rows[i] for i in order],getattr(actor,"_perf_pf_threads",threads),getattr(actor,"_perf_pf_window",window))
        return micro_batches,indices
    dp.prepare_dynamic_batch=planned_dynamic
    # The existing source-patched actor functions hold a private globals dict.
    import inspect
    for method in (A.compute_log_prob,A.update_policy):
        actual=inspect.unwrap(method)
        assert "prepare_dynamic_batch" in actual.__globals__
        actual.__globals__["prepare_dynamic_batch"]=planned_dynamic
    def finish(actor,pf):
        for k in ('hits','misses','wait_seconds'):
            actor._perf_prefetch_stats[k]+=getattr(pf,k)
        pf.close()
    def wrap(name):
        original = getattr(A, name)
        def run(self, data, *args, **kwargs):
            rows = data.non_tensor_batch.get("multi_modal_inputs")
            self._perf_prefetch_stats=dict(hits=0,misses=0,wait_seconds=0.)
            self._prefetcher=None
            tls.actor=self
            if not getattr(self,"_perf_ordered_prefetch",False) and rows is not None and len(rows) and isinstance(rows[0],dict) and "_recipe" in rows[0]:
                self._prefetcher=_Prefetcher(self._lazy_processor,rows,getattr(self,"_perf_pf_threads",threads),getattr(self,"_perf_pf_window",window))
            try:return original(self,data,*args,**kwargs)
            finally:
                if self._prefetcher is not None:finish(self,self._prefetcher)
                self._prefetcher=None;tls.actor=None
        setattr(A,name,run)

    def forward(self, micro_batch, temperature):
        pf = getattr(self, "_prefetcher", None)
        mmi = micro_batch.get("multi_modal_inputs")
        if pf is not None and mmi is not None and len(mmi) and isinstance(mmi[0], dict) and "_recipe" in mmi[0]:
            import numpy as np
            micro_batch = dict(micro_batch)
            micro_batch["multi_modal_inputs"] = np.array([pf.get(m) for m in mmi], dtype=object)
        return original_forward(self, micro_batch, temperature)

    wrap("compute_log_prob")
    wrap("update_policy")
    A._forward_micro_batch, A._prefetch_patched = forward, True
