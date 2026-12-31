"""tput4g engineering switches (11-08). All default off; the baseline copy (grpo_tput4g) does not import this file.

CAPTION_LOGITS_RESPONSE_ONLY=1  actor forward (old log-prob and update) computes lm_head logits only at the positions
    whose next-token label lies in the response window (padded columns [seqlen-response_length-1, seqlen-2]), via the
    HF `logits_to_keep` index tensor; other positions get log-prob 0, exactly as the stock code ignores them after the
    final slice. Padding-free path only (ulysses_size must be 1).
CAPTION_LOGITS_CHECK=N  for the first N forwards per process, also run the stock full-logit path on the same micro-batch
    and print the max |difference| of the response-window log-probs ("[tput] logits_check ...").
Applied by source edit of DataParallelPPOActor._forward_micro_batch BEFORE install_lazy_forward wraps it.
"""
from __future__ import annotations

import os

OLD = (
    "            output = self.actor_module(\n"
    "                input_ids=input_ids_rmpad,\n"
    "                attention_mask=None,\n"
    "                position_ids=position_ids_rmpad,\n"
    "                **multi_modal_inputs,\n"
    "                use_cache=False,\n"
    "            )  # prevent model thinks we are generating\n"
    "            logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)\n"
    "            logits_rmpad.div_(temperature)\n"
    "            # ((total_nnz / sp) + pad)\n"
    "            log_probs = self.log_probs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)\n"
)
NEW = (
    "            assert self.config.ulysses_size == 1, 'response-only logits need ulysses_size 1'\n"
    "            _col = indices % seqlen\n"
    "            _sel = torch.nonzero((_col >= seqlen - response_length - 1) & (_col < seqlen - 1)).squeeze(-1)\n"
    "            if getattr(self, '_perf_exact_mask', False):\n"
    "                from loss_token_selection import loss_token_positions\n"
    "                _sel = loss_token_positions(indices, seqlen, micro_batch['response_mask'])\n"
    "            output = self.actor_module(\n"
    "                input_ids=input_ids_rmpad,\n"
    "                attention_mask=None,\n"
    "                position_ids=position_ids_rmpad,\n"
    "                **multi_modal_inputs,\n"
    "                use_cache=False,\n"
    "                logits_to_keep=_sel,\n"
    "            )  # prevent model thinks we are generating\n"
    "            _lg = output.logits.squeeze(0)  # (len(_sel), vocab_size)\n"
    "            _lg.div_(temperature)\n"
    "            _lp = self.log_probs_from_logits(logits=_lg, labels=input_ids_rmpad_rolled[_sel])\n"
    "            log_probs = _lp.new_zeros(input_ids_rmpad_rolled.shape[0]).index_copy(0, _sel, _lp)\n"
    "            import tput_patches as _tp\n"
    "            if _tp.check_due():\n"
    "                with torch.no_grad():\n"
    "                    _ref = self.actor_module(input_ids=input_ids_rmpad, attention_mask=None,\n"
    "                                             position_ids=position_ids_rmpad, **multi_modal_inputs, use_cache=False)\n"
    "                    _rl = _ref.logits.squeeze(0)\n"
    "                    _rl.div_(temperature)\n"
    "                    _rlp = self.log_probs_from_logits(logits=_rl, labels=input_ids_rmpad_rolled)[_sel]\n"
    "                    _tp.report(float((_rlp.float() - _lp.detach().float()).abs().max()), int(_sel.numel()),\n"
    "                               int(input_ids_rmpad_rolled.shape[0]))\n"
)
_N = [0]


def check_due() -> bool:
    lim = int(os.environ.get("CAPTION_LOGITS_CHECK", "0"))
    _N[0] += 1
    return _N[0] <= lim


def report(diff: float, n_sel: int, n_all: int) -> None:
    print(f"[tput] logits_check call={_N[0]} max_abs_diff={diff:.3e} kept={n_sel}/{n_all}", flush=True)


def _forward_with_keep(self, input_ids, labels=None, logits_to_keep=None, **kwargs):
    """EasyR1's qwen3_vl_model_forward (verl/models/transformers/qwen3_vl.py:251-261) plus logits_to_keep: lm_head only
    on the kept positions. Everything else is the same call."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast
    outputs = self.model(input_ids=input_ids, **kwargs)
    hidden_states = outputs[0]
    if logits_to_keep is not None:
        hidden_states = hidden_states[:, logits_to_keep, :]
    return Qwen3VLCausalLMOutputWithPast(logits=self.lm_head(hidden_states))


def _install_lp_compare() -> None:
    """CAPTION_ROLLOUT_LOGPROBS=1: driver-side comparison of vLLM sampled-token logprobs (processed, i.e. at the rollout
    temperature) with the recomputed old_log_probs on response_mask tokens; one jsonl line per step to
    CAPTION_LOGPROB_CMP_LOG. Measurement only - training still uses the recomputed old_log_probs."""
    import json
    import torch
    import verl.trainer.ray_trainer as RT
    original = RT.compute_advantage

    def compute_advantage(data, *args, **kwargs):
        if "rollout_log_probs" in data.batch.keys():
            m = data.batch["response_mask"].bool()
            d = (data.batch["rollout_log_probs"] - data.batch["old_log_probs"].float())[m]
            a = d.abs()
            q = torch.quantile(a[torch.randperm(a.numel())[:200000]], torch.tensor([.5, .9, .99, .999]))
            rec = {"tokens": int(a.numel()), "mean_diff": float(d.mean()), "mean_abs": float(a.mean()),
                   "abs_p50_p90_p99_p999": [round(float(x), 6) for x in q], "max_abs": float(a.max()),
                   "ratio_exp_absdiff_gt_1.2": float((a > 0.1823).float().mean()),
                   "seq_mean_abs": float((((data.batch["rollout_log_probs"] - data.batch["old_log_probs"].float()).abs() * m).sum(1)
                                          / m.sum(1).clamp(min=1)).mean())}
            path = os.environ.get("CAPTION_LOGPROB_CMP_LOG")
            if path:
                with open(path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            print("[tput] logprob_cmp " + json.dumps(rec), flush=True)
        return original(data, *args, **kwargs)

    RT.compute_advantage = compute_advantage


def install() -> None:
    if os.environ.get("CAPTION_ROLLOUT_LOGPROBS") == "1":
        _install_lp_compare()
    if os.environ.get("CAPTION_LOGITS_RESPONSE_ONLY") != "1":
        return
    # EasyR1 replaces Qwen3VLForConditionalGeneration.forward with a version that drops logits_to_keep; swap the
    # module attribute (monkey_patch imports it by name at patch time) and the class attribute if already applied.
    import verl.models.transformers.qwen3_vl as eq
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
    eq.qwen3_vl_model_forward = _forward_with_keep
    if Qwen3VLForConditionalGeneration.forward.__name__ == "qwen3_vl_model_forward":
        Qwen3VLForConditionalGeneration.forward = _forward_with_keep
    import easyr1_patches
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    if os.getenv("CAPTION_EXACT_OLD_MASK") == "1":
        easyr1_patches.patch_source(DataParallelPPOActor, "compute_log_prob", [(
            '    select_keys = ["input_ids", "attention_mask", "position_ids", "responses"]\n',
            '    select_keys = ["input_ids", "attention_mask", "position_ids", "responses", "response_mask"]\n',
        )])
    easyr1_patches.patch_source(DataParallelPPOActor, "_forward_micro_batch",
                                [(easyr1_patches._dedent4(OLD), easyr1_patches._dedent4(NEW))])
    print("[tput] response-only logits installed (forward=" + Qwen3VLForConditionalGeneration.forward.__name__ + ")", flush=True)
