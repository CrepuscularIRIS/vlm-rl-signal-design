"""Audit stock GRPO before injecting mixed-group evidence credit."""

import json
import os
from collections import defaultdict
from pathlib import Path

ALPHA = 0.0353553


def corrections(scores, crops, excluded, enabled):
    assert len(scores) == len(crops) == len(excluded) == 8
    assert all(y in (0, 1) for y in scores) and all(0 <= c <= 5 for c in crops)
    raw_all = all(scores)
    valid = [i for i in range(8) if not excluded[i]]
    delta = [0.0] * 8
    if enabled and len(valid) >= 2 and raw_all:
        mean = sum(crops[i] for i in valid) / len(valid)
        for i in valid:
            delta[i] = ALPHA * (mean - crops[i])
    return raw_all, delta


def apply(data, mm, scores, step):
    import torch

    enabled = os.environ["CAPTION_SUCCESS_COST"] == "1"
    assert not enabled and float(os.environ["CAPTION_SUCCESS_COST_ALPHA"]) == 0
    assert (
        os.environ["CAPTION_SUCCESS_COST_GATE"] == "raw_all_correct"
        and os.environ["CAPTION_MASK_OVERTURN"] == "1"
    )
    assert all(
        os.environ[key] == "1"
        for key in ("CAPTION_MASK_TRUNCATED", "CAPTION_EXCLUDE_GROUP_STATS")
    )
    evidence = Path(os.environ["SHADOW_EVIDENCE"])
    groups = defaultdict(list)
    for i, uid in enumerate(data.non_tensor_batch["uid"]):
        groups[str(uid)].append(i)
    mask = data.batch["response_mask"].bool()
    adv = data.batch["advantages"]
    counts = mask.sum(-1).tolist()
    first = mask.to(torch.int32).argmax(-1)
    stock = adv.gather(1, first[:, None]).flatten().tolist()
    active_groups = active_rows = active_tokens = stock_tokens = valid_all = 0
    pending = []
    for uid, indices in groups.items():
        assert len(indices) == 8 and not uid.startswith("reset/")
        qid = mm[indices[0]]["caption_qid"]
        assert all(
            mm[i]["caption_qid"] == qid and "r_arm" not in mm[i] for i in indices
        )
        boxes = [mm[i]["caption_recipe"]["boxes"] for i in indices]
        crops = [len(b) for b in boxes]
        ys = [scores[i] for i in indices]
        excluded = [mm[i]["caption_excluded"] for i in indices]
        for i, c in zip(indices, crops):
            assert c == len(mm[i]["caption_grid"]) - 1
        valid = [y for y, x in zip(ys, excluded) if not x]
        valid_all += bool(valid) and all(valid)
        raw_all, delta = corrections(ys, crops, excluded, enabled)
        gate = bool(enabled and raw_all)
        assert abs(sum(delta)) < 1e-10
        assert gate or not any(delta)
        active_groups += any(delta)
        for j, i in enumerate(indices):
            expect = bool(
                mm[i]["caption_last_round_grounding"]
                or mm[i]["caption_terminal"] in ("length", "context_limit", "no_answer")
            )
            assert excluded[j] == expect and counts[i] == (
                0 if expect else mm[i]["caption_gen_tokens"]
            )
            avg = sum(valid) / max(1, len(valid))
            std = (sum((x - avg) ** 2 for x in valid) / max(1, len(valid) - 1)) ** 0.5
            target = 0.0 if expect or not std else (ys[j] - avg) / (std + 1e-6)
            assert abs(stock[i] - target) < 1e-5, (stock[i], target)
            if stock[i] != 0:
                stock_tokens += counts[i]
            if delta[j]:
                assert not excluded[j] and counts[i] > 0
                if all(valid):
                    assert stock[i] == 0
                else:
                    sign = 1 if ys[j] else -1
                    assert sign * stock[i] > 0 and sign * (stock[i] + delta[j]) > 0
                adv[i].masked_fill_(mask[i], stock[i] + delta[j])
                active_rows += 1
                active_tokens += counts[i]
            pending.append(
                dict(
                    step=step,
                    uid=uid,
                    i=i,
                    qid=qid,
                    Y=ys[j],
                    C=crops[j],
                    gate=int(gate),
                    raw_all=int(raw_all),
                    excluded=excluded[j],
                    stock=stock[i],
                    delta=delta[j],
                    advantage=stock[i] + delta[j],
                    policy_tokens=counts[i],
                    gen_tokens=mm[i]["caption_gen_tokens"],
                    excluded_last_ids=mm[i]["excluded_last_ids"],
                    terminal=mm[i]["caption_terminal"],
                    last_grounding=mm[i]["caption_last_round_grounding"],
                    delivered_boxes=boxes[j] if step == 1 else None,
                )
            )
    assert all(r["raw_all"] or r["delta"] == 0 for r in pending)
    from path_credit import credit

    info = credit(data, mm, pending)
    info.update(B0=False)
    for r in pending:
        if r["excluded"]:
            assert r["delta"] == r["stock"] == 0
        elif r["raw_all"]:
            i = r["i"]
            assert (adv[i, mask[i]] == r["delta"]).all()
        elif r["stock"] == 0:
            assert not adv[r["i"]].any()
    info.update(
        excluded=sum(int(r["excluded"]) for r in pending),
        overturn=sum(int(r["last_grounding"]) for r in pending),
        trunc=sum(
            r["terminal"] in ("length", "context_limit", "no_answer") for r in pending
        ),
        train_correct=sum(r["Y"] for r in pending),
        policy_tokens=sum(counts),
    )
    data.batch["returns"] = adv
    with (evidence / "cost_rollouts.jsonl").open("a") as f:
        f.writelines(json.dumps(row) + "\n" for row in pending)
    summary = dict(
        **info,
        step=step,
        groups=len(groups),
        raw_all_groups=sum(r["raw_all"] for r in pending) // 8,
        valid_all_groups=valid_all,
        active_groups=active_groups,
        active_rows=active_rows,
        priced_tokens=active_tokens,
        stock_nonzero_policy_tokens=stock_tokens,
        additional_policy_tokens=sum(
            x["policy_tokens"] for x in pending if x["delta"] and not x["stock"]
        ),
        mixed_priced_success=sum(
            bool(x["delta"]) and x["Y"] == 1 and not x["raw_all"] for x in pending
        ),
        mixed_priced_error=sum(bool(x["delta"]) and x["Y"] == 0 for x in pending),
        mean_crops=sum(x["C"] for x in pending) / len(pending),
        full_rate=sum(x["C"] == 5 for x in pending) / len(pending),
        ratio=active_tokens / stock_tokens if stock_tokens else None,
    )
    with (evidence / "cost_steps.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
