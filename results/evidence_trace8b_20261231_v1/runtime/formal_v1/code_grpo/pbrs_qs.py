"""Turn-level PBRS-qs for the caption GRPO arm."""
from collections import defaultdict
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from forced_answer import prefill, prefix, score_training


def turn_spans(segments):
    """Half-open response token offsets, in stop_baseline.turn_spans format."""
    spans, offset = [], 0
    for tokens, assistant in segments:
        end = offset + len(tokens)
        if assistant:
            spans.append((offset, end, len(spans)))
        offset = end
    return spans


def apply_credit(g0, rewards, uids, excluded, qs, spans, mask, c, eps=1e-6):
    """Apply the centered potential to the stock outcome advantages in-place."""
    if c == 0:
        return g0, None
    groups = defaultdict(list)
    for i, (uid, skip) in enumerate(zip(uids, excluded, strict=True)):
        if not skip:
            groups[uid].append(i)
    credit = [[0.] * len(row) for row in spans]
    for members in groups.values():
        group_rewards = rewards[members]
        sigma = group_rewards.std() if len(members) > 1 else rewards.new_zeros(())
        if sigma == 0:
            continue
        n_turns = max(len(qs[i]) for i in members)
        if any(not qs[i] or qs[i][0] != 0 or len(qs[i]) != len(spans[i]) for i in members):
            raise ValueError("PBRS values and assistant turn spans do not match")
        padded = torch.tensor([[qs[i][min(t, len(qs[i])-1)] for t in range(n_turns)]
                               for i in members], dtype=g0.dtype, device=g0.device)
        centered = c * (padded-padded.mean(dim=0)) / (sigma+eps)
        for local, i in enumerate(members):
            for start, end, t in spans[i]:
                g0[i, start:end] -= centered[local,t] * mask[i,start:end]
                credit[i][t] = float(g0[i,start]) if end > start else 0.
    return g0, credit


def settings():
    enabled = os.getenv("CAPTION_PBRS_QS") == "1"
    coefficient = float(os.getenv("CAPTION_PBRS_C", "1")) if enabled else 0.
    count = int(os.getenv("CAPTION_PBRS_K", "4")) if enabled else 4
    if enabled and (not 0 <= coefficient <= 1 or count < 1):
        raise ValueError("Invalid PBRS coefficient or draw count")
    return enabled, coefficient, count


@contextmanager
def quiet_probe_reward():
    # Worker-side probes share the reward function. Only the driver terminal rewards belong in its answer ledger.
    log = os.environ.pop("CAPTION_PILOT_ANSWER_LOG", None)
    try:
        yield
    finally:
        if log is not None:
            os.environ["CAPTION_PILOT_ANSWER_LOG"] = log


def rollout_probes(engine, proc, proto, states, source_mm, scheduled, requests, samplings, step, count, rank, budget, block_limit=None):
    """Probe the exact scheduled context before sampling its next ordinary turn."""
    from reward_caption import compute_score
    started = perf_counter()
    evidence = os.getenv("CAPTION_PBRS_PROMPT_DIR")
    tokenizer = proc.tokenizer
    audit_path = Path(evidence)/(f"rank{rank}_turn{step}.jsonl" if block_limit else f"rank{rank}.jsonl") if evidence else None
    audit_limit = 24 if audit_path and not audit_path.exists() else 0
    audit = []
    def build_plan(examples):
        plan = []
        for i, request, base in examples:
            state = states[i]
            forced = prefill(request, tokenizer, step, "commit")
            prefix_len = len(forced["prompt_token_ids"]) - len(request["prompt_token_ids"])
            limit = min(base.max_tokens, state["cap"]-len(state["ids"])-prefix_len)
            if limit < 1:
                raise ValueError("No room for the PBRS prefix and continuation")
            first_seed = 1_000_000_000 + rank * 100_000_000 + base.seed * count
            if not 0 <= base.seed*count+count < 100_000_000 or first_seed+count >= 2**31:
                raise ValueError("PBRS seed namespace exhausted")
            state["pbrs"].append({"draws":[], "valid":[], "seed_start":first_seed})
            label = source_mm[i]["env"]["pbrs_target"]
            for draw in range(count):
                params = copy.deepcopy(base)
                params.seed, params.max_tokens, params.logprobs = first_seed+draw, limit, None
                plan.append((i, forced, params, prefix_len, label))
        return plan

    examples = list(zip(scheduled, requests, samplings, strict=True))
    per_block = block_limit // count if block_limit else max(1, len(examples))
    if block_limit and per_block < 1:
        raise ValueError("Probe block cannot hold one trajectory's draws")

    def blocks():
        for start in range(0, len(examples), per_block):
            plan = build_plan(examples[start:start + per_block])
            limit = block_limit or 128
            for offset in range(0, len(plan), limit):
                yield plan[offset:offset + limit]

    generated = 0
    with quiet_probe_reward():
        for chunk in blocks():
            outputs = engine.generate(prompts=[x[1] for x in chunk],
                                      sampling_params=[x[2] for x in chunk], use_tqdm=False)
            for (i, request, params, n_prefix, target), output in zip(chunk, outputs, strict=True):
                state = states[i]
                expected = state["ids"]+request["prompt_token_ids"][-n_prefix:]
                if list(output.prompt_token_ids) != expected:
                    raise ValueError("PBRS engine prompt differs from h_t plus commit prefix")
                result, = output.outputs
                generated += len(result.token_ids)
                text = prefix(step,"commit")+tokenizer.decode(result.token_ids,skip_special_tokens=True)
                reward, valid, errors = score_training(text,target,step,state["env"].available,budget,
                                                       proto,compute_score,result.finish_reason)
                record = state["pbrs"][-1]
                record["draws"].append(reward)
                record["valid"].append(valid)
                if len(audit) < audit_limit:
                    example = dict(step=step, qid=source_mm[i]["env"]["qid"], seed=params.seed,
                                   images=[list(im.size) for im in state["images"]],
                                   normal_prompt_tokens=len(state["ids"]), prefix_tokens=n_prefix,
                                   text=text, gold=target["ground_truth"], reward=reward, valid=valid, errors=errors)
                    if len(audit) in (0,4,8):
                        example["prompt"] = tokenizer.decode(request["prompt_token_ids"],skip_special_tokens=False)
                    audit.append(example)
            if block_limit:
                del outputs, output, result, request, chunk
                engine.reset_prefix_cache()
                engine.llm_engine.reset_mm_cache()
                import ctypes
                ctypes.CDLL(None).malloc_trim(0)
    if audit:
        with audit_path.open("x") as stream:
            for row in audit:
                stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    return perf_counter()-started, len(examples) * count, generated


def record_forwarded_groups(actor, groups):
    path = Path(os.environ["CAPTION_PBRS_TIMING_DIR"])/f"actor_rank{actor.rank}.jsonl"
    skip = getattr(actor, "_caption_skip_zero_adv", os.getenv("CAPTION_SKIP_ZERO_ADV") == "1")
    with path.open("a") as stream:
        stream.write(json.dumps(dict(groups=sorted(groups), skip=skip))+"\n")
