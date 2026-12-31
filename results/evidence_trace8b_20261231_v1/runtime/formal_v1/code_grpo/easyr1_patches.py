"""Engineering patches for grpo_v52m class-4 baselines (10-27), applied by easyr1_caption.install().

- GSPO (loss_avg_mode=seq): stock dp_actor scales each micro-batch loss by its response-token share of the
  mini-batch, which re-weights a per-sequence mean by length. With seq mode the share is the sequence count.
  token mode is unchanged.
- DAPO dynamic sampling: a rollout chunk whose groups are all filtered out raised RuntimeError; it is now skipped
  and the next chunk generated. trainer.max_try_make_batch still bounds the attempts.
- One pass (11-10): see ONE_PASS_EDITS / FIT_EDITS.
- CAPTION_SKIP_ZERO_ADV=1: compact each optimizer mini-batch after computing its original loss denominator.
"""
from __future__ import annotations

import inspect
import os
import sys
import textwrap

SEQ_EDITS = [
    ("                dist.all_reduce(total_response_tokens, op=dist.ReduceOp.SUM)\n",
     "                dist.all_reduce(total_response_tokens, op=dist.ReduceOp.SUM)\n"
     "                total_sequences = torch.tensor(mini_batch.batch[\"response_mask\"].shape[0],\n"
     "                                               device=total_response_tokens.device,\n"
     "                                               dtype=total_response_tokens.dtype)\n"
     "                if __import__(\"os\").getenv(\"CAPTION_EXCLUDE_GROUP_STATS\") == \"1\" and __import__(\"os\").getenv(\"CAPTION_TREE_CREDIT\") != \"1\":\n"
     "                    total_sequences = mini_batch.batch[\"response_mask\"].any(dim=-1).sum()\n"
     "                dist.all_reduce(total_sequences, op=dist.ReduceOp.SUM)\n"),
    ("                    loss = loss * torch.sum(response_mask) * self.world_size / total_response_tokens\n",
     "                    if self.config.loss_avg_mode == \"seq\":\n"
     "                        loss = loss * response_mask.shape[0] * self.world_size / total_sequences.clamp_min(1)\n"
     "                    else:\n"
     "                        loss = loss * torch.sum(response_mask) * self.world_size / total_response_tokens\n"
     "                    if __import__(\"os\").getenv(\"CAPTION_FAIL_NONFINITE\") == \"1\":\n"
     "                        if not torch.isfinite(loss.detach()):\n"
     "                            raise FloatingPointError(\"Nonfinite policy loss\")\n"),
]

ZERO_ADV_EDITS = [
    ("        self.actor_module.train()\n",
     "        self.actor_module.train()\n"
     "        from easyr1_patches import compact_zero_advantage\n"
     "        if (self.config.loss_avg_mode != 'seq' or not self.config.disable_kl\n"
     "                or self.config.loss_type != 'default' or self.config.ulysses_size != 1\n"
     "                or not self.config.dynamic_batching or 'ref_log_probs' in data.batch):\n"
     "            raise ValueError('Zero-advantage skipping requires dynamic sequence-mean GRPO without KL')\n"),
    ("                if self.config.dynamic_batching:\n",
     "                original_sequences = len(mini_batch)\n"
     "                if getattr(self, '_caption_skip_zero_adv', True):\n"
     "                    mini_batch = compact_zero_advantage(\n"
     "                        mini_batch, self.config.micro_batch_size_per_device_for_update)\n"
     "                append_to_dict(metrics, {'actor/zero_adv_skipped': original_sequences - len(mini_batch)})\n"
     "                if self.config.dynamic_batching:\n"),
]


PBRS_ACTOR_EDITS = [
    ('        non_tensor_select_keys = ["multi_modal_inputs"]\n',
     '        non_tensor_select_keys = ["multi_modal_inputs", "uid"]\n'
     '        forwarded_groups = set()\n'),
    ("                if self.config.dynamic_batching:\n",
     "                forwarded_groups.update(str(uid) for uid in mini_batch.non_tensor_batch['uid'])\n"
     "                if __import__('os').getenv('CAPTION_SKIP_ZERO_ADV') != '1':\n"
     "                    append_to_dict(metrics, {'actor/zero_adv_skipped': 0})\n"
     "                if self.config.dynamic_batching:\n"),
    ("        return metrics\n",
     "        from pbrs_qs import record_forwarded_groups\n"
     "        record_forwarded_groups(self, forwarded_groups)\n"
     "        return metrics\n"),
]


def compact_zero_advantage(batch, micro_batch_size):
    """Compact an already-split optimizer mini-batch without altering its loss denominator."""
    import torch
    import torch.distributed as dist

    tensors = batch.batch
    active = ((tensors["advantages"] != 0) & tensors["response_mask"].bool()).any(dim=-1)
    lengths = tensors["attention_mask"].sum(dim=-1)
    token_budget = micro_batch_size * tensors["input_ids"].size(-1)
    active_count = active.sum()
    local_micro_batches = (lengths[active].sum() + token_budget - 1) // token_budget
    sync = torch.stack((-active_count, local_micro_batches))
    dist.all_reduce(sync, op=dist.ReduceOp.MAX)
    neg_min_rows, max_micro_batches = sync.tolist()
    if max_micro_batches == 0:
        # A real zero-loss backward keeps optimizer moments and weight decay on their original schedule.
        return batch[[int(lengths.argmin())]]
    if -neg_min_rows < max_micro_batches:
        # Each rank must execute the same number of nonempty FSDP forward/backward calls.
        return batch
    return batch[active] if not bool(active.all()) else batch

# 11-10 one pass (CAPTION_ONE_PASS=1): when the dataloader is exhausted, the step trains on the groups collected so far
# (partial batch, not refilled from a second pass) and the run then ends (EasyR1 validates and saves after the loop);
# without the env var the stock behaviour (restart the iterator) is kept.
ONE_PASS_EDITS = [
    ("            except StopIteration:\n"
     "                self.data_iterator = iter(self.train_dataloader)\n"
     "                batch_dict = next(self.data_iterator)\n",
     "            except StopIteration:\n"
     "                if __import__(\"os\").environ.get(\"CAPTION_ONE_PASS\") == \"1\":\n"
     "                    self._caption_pass_done = True\n"
     "                    _n = self.config.worker.rollout.n\n"
     "                    _g = 0 if batch is None else len(batch) // _n\n"
     "                    _m = self.config.worker.actor.global_batch_size\n"
     "                    _k = (_g // _m) * _m\n"
     "                    print(f\"[caption] one pass: dataloader exhausted (step {self.global_step}); partial batch groups={_g} used={_k} dropped={_g - _k}\", flush=True)\n"
     "                    return None if _k == 0 else batch[: _k * _n]\n"
     "                self.data_iterator = iter(self.train_dataloader)\n"
     "                batch_dict = next(self.data_iterator)\n"),
]
# 11-10 accounting: groups collected in the step vs the 256 used; the rest are dropped (stock behaviour, now logged).
COUNT_EDITS = [
    ("                print(f\"{current_batch_size=} >= {rollout_batch_size=}. Finish generating.\")\n",
     "                print(f\"{current_batch_size=} >= {rollout_batch_size=}. Finish generating.\")\n"
     "                print(f\"[caption] step {self.global_step}: chunks={num_try_make_batch} groups_collected={current_batch_size} \"\n"
     "                      f\"groups_used={rollout_batch_size} groups_dropped={current_batch_size - rollout_batch_size}\", flush=True)\n"),
]
FIT_EDITS = [
    ("            main_tqdm.update()\n",
     "            main_tqdm.update()\n"
     "            if os.getenv(\"SHADOW_GATE_STOP_STEP\"):\n"
     "                from stage_gate import after_step\n"
     "                after_step(self, timing_raw)\n"),
    ("        while self.global_step < self.training_steps:\n",
     "        while self.global_step < self.training_steps and not getattr(self, \"_caption_pass_done\", False) and not getattr(self, \"_shadow_gate_stop\", False):\n"),
    ("                    batch = self._make_batch_data(metrics=metrics)\n"
     "                    self.actor_rollout_ref_wg.release_rollout_engine()\n",
     "                    batch = self._make_batch_data(metrics=metrics)\n"
     "                    self.actor_rollout_ref_wg.release_rollout_engine()\n"
     "                if batch is None:\n"
     "                    print(\"[caption] one pass: no data left at the start of this step; stopping\", flush=True)\n"
     "                    self.global_step -= 1\n"
     "                    break\n"),
]

FILTER_EDITS = [
    ("                if len(kept_sample_idxs) == 0:\n"
     "                    raise RuntimeError(\"No sample is kept after filtering. Please check your data.\")\n",
     "                if len(kept_sample_idxs) == 0:\n"
     "                    print(\"[caption] filtering kept 0 groups in this chunk; generating the next chunk\", flush=True)\n"
     "                    continue\n"),
]


def patch_source(cls, name: str, edits: list[tuple[str, str]]) -> None:
    """Re-define cls.name from its installed source with exact one-occurrence text edits (fails loudly otherwise)."""
    fn = getattr(cls, name)
    if getattr(fn, "_caption_patched", False):
        return
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError(f"patch anchor for {cls.__name__}.{name} found {src.count(old)} times: {old[:70]!r}")
        src = src.replace(old, new)
    ns = dict(vars(sys.modules[fn.__module__]))
    exec(compile(src, f"<caption patch {cls.__name__}.{name}>", "exec"), ns)
    ns[name]._caption_patched = True
    setattr(cls, name, ns[name])


def install() -> None:
    from verl.trainer.ray_trainer import RayPPOTrainer
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from rolling_checkpoint import install as install_rolling_checkpoint
    install_rolling_checkpoint(RayPPOTrainer)
    capture = ('            gen_batch_output = self.actor_rollout_ref_wg.generate_sequences(gen_batch)',
               '            self._r_inputs.append((gen_batch, new_batch))\n            gen_batch_output = self.actor_rollout_ref_wg.generate_sequences(gen_batch)')
    # Native rollout only. No Reset input capture or suffix collection.
    actor_edits = SEQ_EDITS
    if os.getenv("CAPTION_SKIP_ZERO_ADV") == "1":
        actor_edits = SEQ_EDITS + ZERO_ADV_EDITS
    from gamma_pbrs import all_turn_probes_enabled
    if (os.getenv("CAPTION_PBRS_QS") == "1" or all_turn_probes_enabled()) and os.getenv("CAPTION_PBRS_TIMING_DIR"):
        actor_edits = actor_edits + PBRS_ACTOR_EDITS
    patch_source(DataParallelPPOActor, "update_policy", [(_dedent4(o), _dedent4(n)) for o, n in actor_edits])
    patch_source(RayPPOTrainer, "_make_batch_data", [(_dedent4(o), _dedent4(n)) for o, n in FILTER_EDITS + ONE_PASS_EDITS + COUNT_EDITS])
    patch_source(RayPPOTrainer, "fit", [(_dedent4(o), _dedent4(n)) for o, n in FIT_EDITS])
    if os.getenv("CAPTION_ROLLING_CHECKPOINT") == "1":
        from transactional_checkpoint import install as install_transactional_checkpoint
        install_transactional_checkpoint(RayPPOTrainer)


def _dedent4(text: str) -> str:
    """Anchors are written with class-body indentation; getsource+dedent removes one 4-space level."""
    return "\n".join(line[4:] if line.startswith("    ") else line for line in text.split("\n"))
