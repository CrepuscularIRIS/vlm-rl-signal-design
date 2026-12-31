"""EasyR1 Qwen3-VL caption GRPO adapter grpo_v52m (10-27) = grpo_v52 (B4 code; protocol, reward, ledger unchanged) plus
memory-only changes: CAPTION_LAZY_MM=1 view recipes (rollouts return path + admitted crop boxes; the actor re-renders
per micro-batch) and one shared read-only original image / initial encoding per question within a rollout call.

Run from the installed EasyR1 checkout with this repository on PYTHONPATH.
Requires the existing Ray-worker hook calling install() in every worker.
GPU integration remains a release gate; see REVIEW_20261012.md.
"""
from __future__ import annotations

import copy
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np
import torch
import caption_env as CENV
from caption_contracts import (
    actor_multimodal_inputs, install_lazy_forward, lazy_mm, view_recipe, assistant_reward_batch, flatten_segments, grid_list,
    positions_for_sequence, raw_image_prompt, sampling_for_group, validate_images,
    vision_contract, vllm_preflight,
)

proto = CENV.proto
TURN_MAX_TOKENS = 640
NATIVE_TOOL = os.getenv("CAPTION_NATIVE_TOOL") == "1"
if NATIVE_TOOL:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Terminals whose trajectory is masked from the policy loss when CAPTION_MASK_TRUNCATED=1: single turn hit the
# per-turn token limit (length), context budget exhausted (context_limit), all rounds used without an answer
# (no_answer). Format / protocol errors (invalid) keep their gradient with reward 0.
TRUNCATED_TERMINALS = ("length", "context_limit", "no_answer")

def exclude_trajectory(terminal, last_round_grounding, mask_truncated, mask_overturn):
    return ((mask_truncated and terminal in TRUNCATED_TERMINALS)
            or (mask_overturn and last_round_grounding))


def _engine_overrides() -> dict:
    """CAPTION_ENGINE_KWARGS="k=v,k=v"; entries win over verl's engine kwargs."""
    raw = os.environ.get("CAPTION_ENGINE_KWARGS", "").strip()
    if not raw:
        return {}
    overrides = {}
    for item in raw.split(","):
        key, _, value = item.partition("=")
        key, value = key.strip(), value.strip()
        if value.lower() in ("true", "false"):
            overrides[key] = value.lower() == "true"
        else:
            try:
                overrides[key] = int(value)
            except ValueError:
                try:
                    overrides[key] = float(value)
                except ValueError:
                    overrides[key] = value
    return overrides


def encode_initial(proc, env, head, tail, min_px, max_px, *, question=None, answer_kind=None):
    from verl.utils.dataset import process_image
    messages = [{"role": "system", "content": proto.SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": head + "\n"},
                 {"type": "image"}, {"type": "text", "text": tail}]}]
    if NATIVE_TOOL:
        from native_tool_protocol import initial_text
        text = initial_text(proc, question, answer_kind, CENV.MAX_CROPS)
    else:
        text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    images = [process_image(env.images[0], min_px, max_px)]
    encoded = proc(images=images, text=[text], add_special_tokens=False, return_tensors="pt")
    ids = encoded["input_ids"][0].tolist()
    grid = grid_list(encoded["image_grid_thw"])
    validate_images(ids, grid, proc)
    return ids, images, grid


def receipt_chunk(proc, receipt, last_token):
    # A missing EOS is scaffolding, never a fabricated sampled token.
    im_end = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
    close = "" if last_token == im_end else "<|im_end|>"
    return (close + "\n<|im_start|>user\n" + receipt["head"] +
            "\n<|vision_start|><|image_pad|><|vision_end|>" + receipt["tail"] +
            "<|im_end|>\n<|im_start|>assistant\n")


def caption_getitem(self, index):
    """Build dataset and rollout prefixes from the SAME presented original view."""
    from verl.utils import torch_functional as VF
    example = dict(self.dataset[index])
    if NATIVE_TOOL:
        import baseline_tools as tools
        from benchmark_cases import prompt_suffix
        target = example[self.answer_key]
        answer_kind = "mcq" if target["group"] == "G2" else "short"
        question = example[self.prompt_key].removeprefix("Question: ")
        prompt_fields = dict(question=question, answer_kind=answer_kind)
        expected_system = tools.NATIVE_SYSTEM
        expected_tail = prompt_suffix("native", answer_kind, CENV.MAX_CROPS)
        if example["env_head"] != question:
            raise ValueError(f"Native pool question mismatch: {example.get('uid')}")
    else:
        expected_system = proto.SYSTEM
        expected_tail = proto.first_user_text("", budget=CENV.MAX_CROPS)[1]
        prompt_fields = {}
    if example.get("system") != expected_system:
        raise ValueError("Dataset system differs from the active protocol")
    source_images = example.pop(self.image_key)
    if len(source_images) != 1 or not isinstance(source_images[0], str):
        raise ValueError("Caption training requires one full-resolution original image path")
    image = source_images[0]
    if self.image_dir:
        image = str(Path(self.image_dir) / image)
    tail = example.pop("env_tail")
    if tail != expected_tail:
        raise ValueError(f"Pool crop budget differs from runtime budget {CENV.MAX_CROPS}: {example.get('uid')}")
    env = CENV.CropEnv(image)
    info = {"head": example.pop("env_head"), "tail": tail,
            "system": example.pop("system"), "qid": str(example.get("uid", ""))}  # stable pool question id

    info["round_prompt"] = example[self.prompt_key]
    info["joint_target"] = example[self.answer_key]
    info["prompt_fields"] = prompt_fields
    from gamma_pbrs import all_turn_probes_enabled
    if os.getenv("CAPTION_PBRS_QS") == "1" or all_turn_probes_enabled():
        info["pbrs_target"] = example[self.answer_key]
    if os.getenv("CAPTION_PAIRED_CONTINUE") == "1":
        info["shadow_target"] = example[self.answer_key]
    ids, _, grid = encode_initial(self.processor, env, info["head"], info["tail"],
                                  self.min_pixels, self.max_pixels, **prompt_fields)
    # Never truncate multimodal prompts through their image spans.
    if len(ids) > self.max_prompt_length:
        raise ValueError(f"Caption prompt exceeds budget: {len(ids)} > {self.max_prompt_length}")
    positions = positions_for_sequence(self.processor, ids, grid, axes=4)
    token_ids, attention, positions = VF.postprocess_data(
        input_ids=torch.tensor(ids), attention_mask=torch.ones(len(ids), dtype=torch.long),
        position_ids=positions, max_length=self.max_prompt_length,
        pad_token_id=self.tokenizer.pad_token_id, left_pad=True, truncation="error")
    example.pop(self.prompt_key, None)
    example.update(input_ids=token_ids, attention_mask=attention, position_ids=positions,
                   raw_prompt_ids=raw_image_prompt(ids, grid, self.processor),
                   multi_modal_data={"images": [image], "env": info},
                   ground_truth=example.pop(self.answer_key))
    return example


def install():
    """Install once in driver AND Ray actor/reward workers; no protocol rewrite."""
    from verl.utils.dataset import RLHFDataset
    from verl.workers.rollout.vllm_rollout_spmd import vLLMRollout
    from verl.workers.fsdp_workers import FSDPWorker
    from verl.workers.reward.function import AutoRewardManager
    if getattr(vLLMRollout, "_caption_contracts_installed", False):
        return True
    if os.getenv("CAPTION_DIAG_DIR"):
        from caption_diagnostics import install as install_diagnostics
        install_diagnostics()
    if os.getenv("CAPTION_MM_EVICTION_FIX") == "1":
        from mm_cache_eviction_fix import install as install_mm_fix
        install_mm_fix()
    if os.environ.get("BG_BODY_READER")=="1":
        import body_reader
        body_reader.install()
    original_init = vLLMRollout.__init__

    def rollout_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._caption_processor = kwargs.get("processor") or (args[3] if len(args) > 3 else None)
        if self._caption_processor is None:
            raise ValueError("Caption rollout requires the training processor")
        engine = self.inference_engine.llm_engine
        model_config = getattr(engine, "model_config", None)
        if model_config is None:
            model_config = engine.vllm_config.model_config
        if model_config.hf_config.model_type != "qwen3_vl":
            raise ValueError("This adapter is scoped to Qwen3-VL")
        contract = vision_contract(self._caption_processor, model_config.hf_config)
        from vllm.multimodal import MULTIMODAL_REGISTRY
        self._caption_mm_processor = MULTIMODAL_REGISTRY.create_processor(
            model_config, tokenizer=self._caption_processor.tokenizer)
        print(f"[caption] vision_contract={contract}", flush=True)

    RLHFDataset.__getitem__ = caption_getitem
    overrides = _engine_overrides()
    if overrides:
        import verl.workers.rollout.vllm_rollout_spmd as spmd
        if getattr(spmd.LLM, "_caption_engine_overrides", None) != tuple(sorted(overrides)):
            real_llm = getattr(spmd.LLM, "_caption_real_llm", None) or spmd.LLM

            def llm_with_overrides(*args, **kwargs):
                kwargs.update(overrides)
                return real_llm(*args, **kwargs)

            llm_with_overrides._caption_real_llm = real_llm
            llm_with_overrides._caption_engine_overrides = tuple(sorted(overrides))
            spmd.LLM = llm_with_overrides
        print(f"[caption] engine overrides={overrides}", flush=True)
    vLLMRollout.__init__ = rollout_init
    vLLMRollout.generate_sequences = generate_sequences_multiturn
    FSDPWorker._process_multi_modal_inputs = actor_multimodal_inputs
    # The original manager assumes a contiguous prefix mask and truncates the answer.
    AutoRewardManager.compute_reward = assistant_reward_batch
    import staged_io
    staged_io.install()
    import update_ledger
    update_ledger.install()  # 11-10: before easyr1_patches - its fit / _make_batch_data copies snapshot ray_trainer globals
    import easyr1_patches
    easyr1_patches.install()  # source-anchor patches first: they read the stock update_policy source
    import tput_patches
    tput_patches.install()  # tput4g: optional response-only logits (before install_lazy_forward)
    if os.getenv("CAPTION_UPDATE_PROBE_DIR"):
        from update_ledger import install_optimizer_probe
        install_optimizer_probe()
    if lazy_mm():
        install_lazy_forward()
        if os.getenv("CAPTION_ORDERED_PREFETCH") == "1":
            from ordered_prefetch import install_prefetch
        else:
            from caption_contracts import install_prefetch
        install_prefetch()  # after install_lazy_forward: its forward wraps the lazy one
    if os.getenv("CAPTION_REPLAY_DIR"):
        from actor_replay import install as install_replay
        install_replay()
    if os.getenv("CAPTION_FROZEN_VISION_CACHE") == "1":
        from frozen_vision_train import install as install_frozen_vision
        install_frozen_vision()
    print(f"[caption] grpo_v52m lazy_mm={lazy_mm()} patches=seq_outer_weight,filter_empty_chunk", flush=True)
    if NATIVE_TOOL:
        print("[caption] native tool protocol image_zoom_in_tool bbox=[0,1000]", flush=True)
    vLLMRollout._caption_contracts_installed = True
    return True


def _fresh_env(src):
    """Step-1 copy of a question's CropEnv sharing its read-only full image and presented original."""
    env = object.__new__(CENV.CropEnv)
    env.full, env.W, env.H = src.full, src.W, src.H
    env.boxes, env.images, env.available, env.crops = [src.boxes[0]], [src.images[0]], ["original_image"], 0
    return env


@torch.no_grad()
def generate_sequences_multiturn(self, prompts):
    from verl.utils.dataset import process_image
    from tensordict import TensorDict
    from verl.protocol import DataProto

    proc = self._caption_processor
    n, base_sampling = sampling_for_group(self.sampling_params, prompts.meta_info)
    pbrs = os.getenv("CAPTION_PBRS_QS") == "1" and n > 1
    from gamma_pbrs import DRAWS, GAMMA, PROBE_BLOCK, all_turn_probes_enabled, enabled, validate_settings
    from tcr_pbrs import enabled as tcr_enabled
    all_turn_probes = all_turn_probes_enabled() and n > 1
    tcr = tcr_enabled() and n > 1
    if sum((pbrs, enabled() and n > 1, tcr)) > 1:
        raise ValueError("Enable only one caption turn-credit method")
    credit_enabled = pbrs or all_turn_probes
    bbox_cfg = None
    if n > 1 and os.getenv("CAPTION_BBOX_CREDIT") == "1":
        from bbox_credit import settings as bbox_settings
        bbox_cfg = bbox_settings()
    if bbox_cfg:
        if credit_enabled or NATIVE_TOOL or n != 8 or CENV.MAX_CROPS != 5:
            raise ValueError("B4 requires standalone Caption v5.1 GRPO G8/B5")
        from bbox_credit import load_cards, root_record, delivered_action
        bbox_cards = load_cards(bbox_cfg["cards_path"])
    if credit_enabled:
        from pbrs_qs import rollout_probes, settings, turn_spans
        from pbrs_delta import tool_settings
        beta, sigma_tool = tool_settings()
        _, coefficient, draw_count = settings()
        if all_turn_probes:
            validate_settings(1. if tcr else GAMMA)
            coefficient, draw_count = 1., DRAWS
        track_crops = bool(beta) or all_turn_probes
        if NATIVE_TOOL or n != 8 or CENV.MAX_CROPS != 5:
            raise ValueError("PBRS requires eight caption rollouts with a five-crop budget")
        rank = torch.distributed.get_rank()
        if beta and (not coefficient or os.getenv("CAPTION_EXCLUDE_GROUP_STATS") != "1"):
            raise ValueError("V7 requires PBRS probes and G0 group exclusion")
        if not getattr(self, "_caption_logged_credit", False):
            print(f"[caption] credit all_turn_probes={all_turn_probes} tcr={tcr} c={coefficient} K={draw_count} beta={beta} sigma_tool={sigma_tool} "
                  f"crop_budget={CENV.MAX_CROPS} turn_tokens={TURN_MAX_TOKENS} skip_zero="
                  f"{os.getenv('CAPTION_SKIP_ZERO_ADV', '0')}", flush=True)
            self._caption_logged_credit = True
    if n != 1 and os.getenv("CAPTION_EXPECT_TEMPERATURE"):
        expected_temperature = float(os.environ["CAPTION_EXPECT_TEMPERATURE"])
        if n != 8 or base_sampling.temperature != expected_temperature or base_sampling.top_p != 1.0:
            raise RuntimeError(f"Unexpected training sampling: n={n}, {base_sampling}")
        if not getattr(self, "_caption_logged_sampling", False):
            print(f"[caption] effective sampling n={n} temperature={base_sampling.temperature} top_p={base_sampling.top_p}", flush=True)
            self._caption_logged_sampling = True
    input_ids = prompts.batch["input_ids"].repeat_interleave(n, dim=0)
    attention = prompts.batch["attention_mask"].repeat_interleave(n, dim=0)
    original_positions = prompts.batch["position_ids"].repeat_interleave(n, dim=0)
    if original_positions.ndim != 3 or original_positions.shape[1] not in (3, 4):
        raise ValueError("Missing Qwen3-VL mRoPE axes in dataset")
    axes = original_positions.shape[1]
    source_mm = [mm for mm in prompts.non_tensor_batch["multi_modal_data"] for _ in range(n)]
    min_px, max_px = prompts.meta_info["min_pixels"], prompts.meta_info["max_pixels"]
    response_length = int(self.config.response_length)
    context_length = int(getattr(self.config, "max_model_len", None) or
                         (input_ids.shape[-1] + response_length))
    states, shared = [], {}
    for i, mm in enumerate(source_mm):
        info = mm["env"]
        key = (mm["images"][0], info["head"], info["tail"], tuple(info["prompt_fields"].items()))
        if key not in shared:  # one decode / presentation / encoding per question; siblings share read-only objects
            env0 = CENV.CropEnv(mm["images"][0])
            shared[key] = (env0, *encode_initial(proc, env0, info["head"], info["tail"], min_px, max_px,
                                                **info["prompt_fields"]))
        env0, ids0, images0, grid0 = shared[key]
        env, ids, images, grid = _fresh_env(env0), list(ids0), list(images0), [list(g) for g in grid0]
        supplied = input_ids[i][attention[i].bool()].detach().cpu().tolist()
        if ids != supplied:
            raise ValueError("Dataset/rollout prefix mismatch; rebuild data with the installed adapter")
        states.append({"env": env, "ids": ids, "images": images, "grid": grid, "segments": [],
                       "initial_length": len(ids), "proc_tokens": 0, "cap": min(len(ids) + response_length, context_length),
                       "terminal": "no_answer"})
        if bbox_cfg:
            states[-1]["bbox_credit"] = root_record(
                bbox_cards, info.get("qid", ""), mm["images"][0], env.full.size, images[0].size)
    if credit_enabled:
        for state in states:
            state["pbrs"] = [] if all_turn_probes else [{"draws":[], "valid":[]}]
            if track_crops:
                state["turn_crops"] = []
    import time as _time
    _tt = {"preflight": 0.0, "vllm": 0.0, "env": 0.0, "rounds": [], "t0": _time.time()}
    from tree_credit import enabled as tree_enabled, metadata
    tree_mode = tree_enabled(n)
    if tree_mode:
        assert not (NATIVE_TOOL or credit_enabled or bbox_cfg or os.getenv("CAPTION_PAIRED_CONTINUE")=="1") and CENV.MAX_CROPS==5
    is_reset = "r_start" in source_mm[0]
    assert all(("r_start" in m) == is_reset for m in source_mm)
    if is_reset:
        from direct_r import inject
        for st, m in zip(states, source_mm):
            inject(st, m["r_start"], proc, min_px, max_px)
    active = list(range(len(states)))
    for round_index in range(int(is_reset), CENV.MAX_CROPS + 1 + int(NATIVE_TOOL)):
        _a = _time.time()
        if not active:
            break
        requests, samplings, scheduled = [], [], []
        global seq_counter
        seq_counter = getattr(generate_sequences_multiturn, "_seq", 0)
        for i in active:
            state = states[i]
            if round_index > CENV.MAX_CROPS and not state.get("native_budget_reply"):
                continue
            remaining = state["cap"] - len(state["ids"])
            if remaining <= 0:
                state["terminal"] = "context_limit"
                continue
            requests.append((state["ids"], state["images"], state["grid"]))  # preflight below (same checks)
            sampling = copy.deepcopy(base_sampling)
            sampling.seed = ((self.config.seed or 42) * 1000003 + seq_counter) % (2**31)  # 组内不重复且可复现
            seq_counter += 1
            sampling.max_tokens = min(TURN_MAX_TOKENS, remaining)
            if os.getenv("CAPTION_ROLLOUT_LOGPROBS") == "1":
                sampling.logprobs = 0  # tput4g: sampled-token logprob only; sampling unchanged
            samplings.append(sampling)
            scheduled.append(i)
        if not scheduled:
            break
        _nt = int(os.getenv("CAPTION_PREFLIGHT_THREADS", "0"))
        if _nt > 1:  # tput4g: identical vllm_preflight checks, run concurrently; order preserved by map()
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(_nt) as _ex:
                requests = list(_ex.map(lambda r: vllm_preflight(self._caption_mm_processor, r[0], r[1], r[2], proc), requests))
        elif round_index > 0 and os.getenv("CAPTION_PREFLIGHT_FULL") != "1":
            # 11-10 speed: the prefix of every request was fully checked in round 0 and each new receipt (its image
            # included) was checked against vLLM when it was added, so only the raw prompt is built here
            requests = [{"prompt_token_ids": raw_image_prompt(r[0], r[2], proc), "multi_modal_data": {"image": r[1]}}
                        for r in requests]
        else:  # 11-10 speed (same checks): identical (ids, image objects) are checked once - in round 0 the 16 siblings
            # of a question share the same prompt ids and the same initial image objects
            _seen = {}
            _out = []
            for r in requests:
                k = (len(r[0]), hash(tuple(r[0])), tuple(id(x) for x in r[1]))
                if k not in _seen or _seen[k][0] != r[0]:
                    _seen[k] = (list(r[0]), vllm_preflight(self._caption_mm_processor, r[0], r[1], r[2], proc))
                checked = _seen[k][1]
                _out.append({"prompt_token_ids": list(checked["prompt_token_ids"]), "multi_modal_data": {"image": r[1]}})
            requests = _out
            _seen = None
        if os.getenv("CAPTION_DIAG_DIR"):
            from caption_diagnostics import emit
            emit("rollout_turn", round_index=round_index, trajectory_indices=scheduled,
                 prompt_lengths=[len(states[i]["ids"]) for i in scheduled],
                 image_counts=[len(states[i]["images"]) for i in scheduled],
                 grids=[states[i]["grid"] for i in scheduled],
                 generation_budgets=[s.max_tokens for s in samplings])
        _b = _time.time(); _tt["preflight"] += _b - _a
        if credit_enabled and coefficient and (all_turn_probes or round_index > 0):
            seconds, count, tokens = rollout_probes(self.inference_engine, proc, proto, states, source_mm,
                scheduled, requests, samplings, round_index+1, draw_count, rank, CENV.MAX_CROPS,
                block_limit=PROBE_BLOCK if all_turn_probes else None)
            _tt["qs_seconds"] = _tt.get("qs_seconds",0.) + seconds
            _tt["qs_draws"] = _tt.get("qs_draws",0) + count
            _tt["qs_tokens"] = _tt.get("qs_tokens",0) + tokens
            _b = _time.time()
        outputs = self.inference_engine.generate(prompts=requests, sampling_params=samplings, use_tqdm=False)
        if n == 8: __import__("staged_io").sampled(self, outputs)
        _c = _time.time(); _tt["vllm"] += _c - _b
        _tt["rounds"].append([len(scheduled), sum(len(o.outputs[0].token_ids) for o in outputs), round(_c - _b, 2)])
        if len(outputs) != len(scheduled):
            raise RuntimeError("vLLM output count differs from scheduled trajectories")
        next_active = []
        for i, output in zip(scheduled, outputs):
            state = states[i]
            if len(output.outputs) != 1:
                raise RuntimeError("Group already expanded; engine must generate n=1")
            if list(output.prompt_token_ids) != state["ids"]:
                raise RuntimeError("vLLM actual prompt differs from CPU-validated token ledger")
            completion = output.outputs[0]
            sampled = list(completion.token_ids)
            if len(state["ids"]) + len(sampled) > state["cap"]:
                raise RuntimeError("Engine exceeded the reserved context budget")
            state["proc_tokens"] += len(state["ids"]) + len(sampled)  # this turn's full input + output
            state["segments"].append((sampled, True))
            if credit_enabled and track_crops:
                state["turn_crops"].append(None)
            if completion.logprobs is not None:
                state.setdefault("rlp", []).append([float(d[t].logprob) for t, d in zip(sampled, completion.logprobs)])
            state["ids"] += sampled
            text = proc.tokenizer.decode(sampled, skip_special_tokens=True).strip()
            if NATIVE_TOOL or credit_enabled or os.getenv("CAPTION_FIRST_BATCH_PATH"):
                state.setdefault("audit_turns", []).append(text)
            if not sampled or completion.finish_reason == "length":
                state["terminal"] = "length"
                continue
            if NATIVE_TOOL:
                from native_tool_protocol import advance, receipt_text
                replies, new_images = advance(state, text, final_round=round_index >= CENV.MAX_CROPS)
                if not replies:
                    continue
                chunk = receipt_text(proc, replies, sampled[-1])
            else:
                try:
                    parsed = proto.parse_step(text)
                    errors = proto.check_step(parsed, expected_step=round_index + 1,
                                              crops_used=state["env"].crops,
                                              available=state["env"].available, budget=CENV.MAX_CROPS)
                except (ValueError, KeyError, TypeError):
                    parsed, errors = {}, ["parse_error"]
                if round_index == CENV.MAX_CROPS and parsed.get("kind") == "grounding":
                    state["last_round_grounding"] = True
                if errors or parsed.get("kind") not in ("answer", "grounding"):
                    state["terminal"] = "invalid"
                    continue
                if parsed["kind"] == "answer":
                    state["terminal"] = "answer"
                    continue
                receipt = state["env"].step(parsed)
                if receipt is None:
                    state["terminal"] = "invalid"
                    continue
                if credit_enabled and track_crops:
                    state["turn_crops"][-1] = dict(box_abs=state["env"].boxes[-1], source=parsed["source"])
                new_images = [receipt["image"]]
                chunk = receipt_chunk(proc, receipt, sampled[-1])
            images = [process_image(im, min_px, max_px) for im in new_images]
            if images:
                encoded = proc(images=images, text=[chunk], add_special_tokens=False, return_tensors="pt")
                receipt_ids = encoded["input_ids"][0].tolist()
                receipt_grid = grid_list(encoded["image_grid_thw"])
            else:
                receipt_ids = proc.tokenizer.encode(chunk, add_special_tokens=False)
                receipt_grid = []
            validate_images(receipt_ids, receipt_grid, proc)
            if images and os.getenv("CAPTION_PREFLIGHT_FULL") != "1":
                vllm_preflight(self._caption_mm_processor, receipt_ids, images, receipt_grid, proc)
            # Add the observation atomically, leaving at least one token for continuation.
            if len(state["ids"]) + len(receipt_ids) + 1 > state["cap"]:
                state["terminal"] = "context_limit"
                continue
            if bbox_cfg and state.get("bbox_credit") is not None and images:
                # The observation becomes creditable only at the successful
                # receipt-commit boundary, after context/pixel validation.
                event = delivered_action(
                    proc.tokenizer, sampled, parsed,
                    len(state["ids"])-state["initial_length"]-len(sampled),
                    state["env"].boxes[-1], images[0].size, state["env"].boxes[:-1],
                    state["env"].full.size, CENV.MIN_CROP_PX)
                state["bbox_credit"]["actions"].append(event)
            if n == 8 and os.environ["FW_VARIANT"] == "evidence_trace":
                from g0 import grounding_span
                off = len(state["ids"]) - state["initial_length"] - len(sampled)
                try:
                    span = grounding_span(proc.tokenizer.convert_ids_to_tokens(sampled), parsed, off)
                except (AssertionError, ValueError, KeyError, TypeError):
                    span = (-1, -1)
                state.setdefault("g0_spans", []).append(span)
            state["segments"].append((receipt_ids, False))
            state["ids"] += receipt_ids
            state["images"].extend(images)
            state["grid"] += receipt_grid
            next_active.append(i)
        generate_sequences_multiturn._seq = seq_counter
        _tt["env"] += _time.time() - _c
        active = next_active

    shadow_records = None
    if os.getenv("CAPTION_PAIRED_CONTINUE") == "1" and n > 1:
        assert n == 8 and not credit_enabled and not bbox_cfg and not NATIVE_TOOL and CENV.MAX_CROPS == 5
        from paired_rollout import post_rollout
        self._shadow_call = getattr(self, "_shadow_call", 0) + 1
        shadow_records, timing = post_rollout(self.inference_engine, proc, proto, states, source_mm, n,
            os.getenv("CAPTION_MASK_TRUNCATED") == "1", os.getenv("CAPTION_MASK_OVERTURN", "1") == "1",
            torch.distributed.get_rank(), self._shadow_call, self._caption_mm_processor, base_sampling, min_px, max_px)
        _tt["paired_aux_s"] = timing["seconds"]
        _tt["paired_aux_requests"] = timing["requests"]
        _tt["paired_aux_tokens"] = timing["counts"].get("generated_tokens", 0)
    joint_rows = None
    if n == 8:
        assert os.environ["FW_VARIANT"] == "evidence_trace"
        from fw_rollout import prepare
        from live_parity import compare
        compare(self.inference_engine, proc)
        joint_rows, joint_time = prepare(self.inference_engine, proc, proto, states, source_mm, n, exclude=exclude_trajectory)
        _tt.update(joint_time)
    _tt["total"] = round(_time.time() - _tt.pop("t0"), 2)
    if credit_enabled:
        msg = dict(rank=rank, call=getattr(self,"_pbrs_call",0)+1,
                   rollout_s=_tt["total"], probe_s=_tt.get("qs_seconds",0.),
                   probe_draws=_tt.get("qs_draws",0), probe_tokens=_tt.get("qs_tokens",0))
        self._pbrs_call = msg["call"]
        with (Path(os.environ["CAPTION_PBRS_TIMING_DIR"])/f"rank{rank}.jsonl").open("a") as stream:
            stream.write(__import__("json").dumps(msg)+"\n")
    print("[tput] gen_call " + __import__("json").dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in _tt.items()}), flush=True)
    size, prompt_width = input_ids.shape
    device = input_ids.device
    responses = torch.full((size, response_length), self.pad_token_id, dtype=torch.long, device=device)
    loss_mask = torch.zeros_like(responses)
    response_attention = torch.zeros_like(responses)
    positions = torch.zeros((size, axes, prompt_width + response_length), dtype=torch.long, device=device)
    final_mm = []
    rollout_lp = torch.zeros((size, response_length), dtype=torch.float32, device=device) if os.getenv("CAPTION_ROLLOUT_LOGPROBS") == "1" else None
    mask_truncated = os.getenv("CAPTION_MASK_TRUNCATED") == "1"
    mask_overturn = os.getenv("CAPTION_MASK_OVERTURN", "1") == "1"
    if not (mask_truncated and mask_overturn and os.getenv("CAPTION_EXCLUDE_GROUP_STATS")=="1"):
        raise RuntimeError("three-way mask mismatch")
    n_masked = Counter()
    for i, state in enumerate(states):
        ids, mask = flatten_segments(state["segments"], response_length)
        length = len(ids)
        responses[i, :length] = torch.tensor(ids, dtype=torch.long, device=device)
        last_grounding = state.get("last_round_grounding", False)
        excluded = exclude_trajectory(state["terminal"], last_grounding, mask_truncated, mask_overturn)
        if excluded:
            mask = [0] * len(mask)  # 11-09 (Mini-o3 sec 3.3): budget ran out before an answer -> no policy update
            n_masked["overturn" if last_grounding else state["terminal"]] += 1
        loss_mask[i, :length] = torch.tensor(mask, dtype=torch.long, device=device)
        if n == 8 or os.getenv("CAPTION_FIRST_BATCH_PATH"):
            cursor = 0
            receipt_spans = []
            for tokens, assistant in state["segments"]:
                expected_policy = int(assistant and not excluded)
                if any(value != expected_policy for value in mask[cursor:cursor + len(tokens)]):
                    raise RuntimeError("Policy mask differs from rollout segments")
                if not assistant:
                    receipt_spans.append([cursor, cursor + len(tokens)])
                cursor += len(tokens)
            if cursor != length:
                raise RuntimeError("Policy mask segments do not cover response")
            state["receipt_spans"] = receipt_spans
        if rollout_lp is not None:
            _seq, _it = [], iter(state.get("rlp", []))
            for _tok, _is_a in state["segments"]:
                _seq += next(_it) if _is_a else [0.0] * len(_tok)
            rollout_lp[i, :len(_seq)] = torch.tensor(_seq, dtype=torch.float32, device=device)
        response_attention[i, :length] = 1
        validate_images(state["ids"], state["grid"], proc)
        expected = positions_for_sequence(proc, state["ids"], state["grid"], axes).to(device)
        offset = prompt_width - state["initial_length"]
        positions[i, :, offset:prompt_width + length] = expected
        recipe = view_recipe(source_mm[i]["images"][0], state["env"].boxes[1:], len(state["images"]), min_px, max_px)
        if is_reset and source_mm[i]["r_start"]["arm"] == "B":
            recipe["overview_first"] = True
        final_mm.append({"images": None if lazy_mm() else state["images"], "caption_recipe": recipe,
                         "caption_grid": state["grid"],
                         "caption_terminal": state["terminal"], "caption_crops": state["env"].crops,
                         "caption_qid": source_mm[i]["env"].get("qid", ""),
                         "caption_gen_tokens": sum(len(tokens) for tokens, assistant in state["segments"] if assistant),
                         "caption_last_round_grounding": state.get("last_round_grounding", False),
                         "caption_excluded": excluded,
                         "excluded_last_ids": next((ids for ids,a in reversed(state["segments"]) if a), []) if excluded else None,
                         "caption_proc_tokens": state["proc_tokens"]})
        assert not is_reset
        if is_reset:
            final_mm[-1].update(r_arm=source_mm[i]["r_start"]["arm"], r_prefix=state["r_prefix"])
        if joint_rows is not None:
            final_mm[-1]["joint"] = joint_rows[i]
        final_mm[-1]["g0_spans"] = state.get("g0_spans", [])
        if tree_mode:
            final_mm[-1]["caption_tree"] = metadata(state,proc.tokenizer)
        if shadow_records is not None:
            final_mm[-1]["caption_pair"] = shadow_records[i]
        if credit_enabled:
            spans = turn_spans(state["segments"])
            records = state["pbrs"] if coefficient else [{"draws":[], "valid":[]}] * len(spans)
            if len(records) != len(spans):
                raise ValueError("PBRS rollout did not record every sampled assistant turn")
            final_mm[-1].update(caption_turn_spans=spans, caption_pbrs=records,
                               caption_boxes_abs=state["env"].boxes[1:])
            if track_crops:
                final_mm[-1]["caption_turn_crops"] = state["turn_crops"]
        if bbox_cfg and state.get("bbox_credit") is not None:
            final_mm[-1]["caption_bbox_credit"] = state["bbox_credit"]
        if "audit_turns" in state:
            final_mm[-1]["caption_audit_turns"] = state["audit_turns"]
        if NATIVE_TOOL:
            final_mm[-1]["caption_native_calls"] = state.get("native_calls", [])
        if "receipt_spans" in state:
            final_mm[-1]["caption_receipt_spans"] = state["receipt_spans"]
    batch = TensorDict({"prompts": input_ids, "responses": responses,
                        "input_ids": torch.cat((input_ids, responses), dim=-1),
                        "attention_mask": torch.cat((attention, response_attention), dim=-1),
                        "response_mask": loss_mask, "position_ids": positions}, batch_size=size)
    if rollout_lp is not None:
        batch["rollout_log_probs"] = rollout_lp
    print(f"[caption] truncation_masked={dict(n_masked)} (enabled={mask_truncated})", flush=True)
    print(f"[caption] trajectories={size} terminal_answers={sum(s['terminal']=='answer' for s in states)} "
          f"invalid={sum(s['terminal']=='invalid' for s in states)} "
          f"length={sum(s['terminal']=='length' for s in states)} "
          f"context_limits={sum(s['terminal']=='context_limit' for s in states)}", flush=True)
    out = DataProto(batch=batch, non_tensor_batch={"multi_modal_data": np.array(final_mm, dtype=object)},
                    meta_info=dict(prompts.meta_info))
    states = shared = requests = outputs = None  # drop references before trimming
    _release_host_memory()
    return out


def _release_host_memory():
    """11-09 memory fix (no effect on values): drop rollout garbage and return freed heap to the OS. Per-request vLLM
    pixel_values (~48 MB per 2M-pixel view) are freed after each call, but glibc kept the pages (worker anon grew
    ~40 GiB per generation and did not come back)."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def main():
    os.environ["CAPTION_GRPO_PATCH"] = "1"
    install()
    import verl.trainer.main as trainer
    trainer.main()


if __name__ == "__main__":
    main()
