"""One-step audit of zero-advantage compaction with shared rollout and old log-probs."""
import os
from pathlib import Path
import json
from time import perf_counter

import torch
import torch.distributed as dist


def install():
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    update = DataParallelPPOActor.update_policy

    def dual_update(self, data, *args, **kwargs):
        replay_start = perf_counter()
        if self.actor_optimizer.state or hasattr(self, "_caption_skip_zero_adv"):
            raise RuntimeError("Actor replay requires a fresh optimizer and a single Runner update")
        params = [p for p in self.actor_module.parameters() if p.requires_grad]
        initial = [p.detach().to("cpu", copy=True) for p in params]
        initial_probes = [p.detach().flatten()[:4096].clone() for p in initial]
        config = [group.copy() for group in self.actor_optimizer.param_groups]
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()
        measurements = []
        for enabled in (False, True):
            self._caption_skip_zero_adv = enabled
            if os.getenv("CAPTION_REPLAY_USE_INITIAL_LR") == "1":
                for group in self.actor_optimizer.param_groups:
                    group["lr"] = group["initial_lr"]
            dist.barrier()
            torch.cuda.synchronize()
            start = perf_counter()
            metrics = update(self, data, *args, **kwargs)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            measurements.append({
                "enabled": enabled, "seconds": elapsed,
                "grad_norm": metrics["actor/grad_norm"],
                "skipped": metrics["actor/zero_adv_skipped"],
            })
            probes = [p.detach().flatten()[:4096].to("cpu", copy=True) for p in params]
            measurements[-1].update(
                optimizer_steps=len(metrics["actor/grad_norm"]),
                lr=float(self.actor_optimizer.param_groups[0]["lr"]),
                max_abs_parameter_change=max(float((a-b).abs().max()) for a,b in zip(initial_probes,probes,strict=True) if a.numel()),
            )
            if not enabled:
                reference = probes
                self.actor_optimizer.zero_grad(set_to_none=True)
                self.actor_optimizer.state.clear()
                for group, saved in zip(self.actor_optimizer.param_groups, config, strict=True):
                    group.update(saved)
                with torch.no_grad():
                    for param, saved in zip(params, initial, strict=True):
                        param.copy_(saved)
                initial = None
                torch.set_rng_state(rng)
                torch.cuda.set_rng_state(cuda_rng)
                torch.cuda.empty_cache()
        delta = max(float((a-b).abs().max()) for a,b in zip(reference,probes,strict=True) if a.numel())
        rank = dist.get_rank()
        if os.getenv("CAPTION_REPLAY_USE_INITIAL_LR") == "1":
            for group, saved in zip(self.actor_optimizer.param_groups, config, strict=True):
                group["lr"] = saved["lr"]
        receipt = dict(rank=rank, max_abs_parameter_probe_diff=delta, arms=measurements,
                       scheduled_lr=config[0]["lr"], replay_wall_seconds=perf_counter()-replay_start)
        path = Path(os.environ["CAPTION_REPLAY_DIR"])/f"rank{rank}.json"
        path.write_text(json.dumps(receipt,indent=2)+"\n")
        return metrics

    DataParallelPPOActor.update_policy = dual_update
