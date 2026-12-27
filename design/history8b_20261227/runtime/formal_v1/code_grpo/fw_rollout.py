"""Worker hook after natural G8 generation, before actor update."""

from array import array
from collections import Counter
from pathlib import Path
import json
import math
import os
import time
import torch

from fw_layout import layout
from depth_body import suffix


def plan(states, mm, tok, proto, exclude):
    from reward_caption import compute_score
    from pbrs_qs import quiet_probe_reward

    if len(states) != len(mm) or len(states) % 8:
        raise ValueError("incomplete G8")
    rows, req = [], []
    for base in range(0, len(states), 8):
        group = states[base : base + 8]
        meta = mm[base : base + 8]
        env = meta[0]["env"]
        q, target = env["qid"], env["joint_target"]
        kind = target["group"]
        if (
            not q
            or kind not in ("G2", "G4")
            or any(
                x["env"]["qid"] != q
                or x["env"]["joint_target"] != target
                or x["images"][0] != meta[0]["images"][0]
                for x in meta
            )
        ):
            raise ValueError("G8 question or target mismatch")
        inputs = [
            dict(
                response=tok.decode(
                    [x for ids, a in s["segments"] if a for x in ids],
                    skip_special_tokens=True,
                ).strip()
                if s["terminal"] == "answer"
                else "",
                ground_truth=target,
            )
            for s in group
        ]
        with quiet_probe_reward():
            ys = compute_score(inputs)
        cache = {}
        for s, y in zip(group, ys, strict=True):
            skip = exclude(
                s["terminal"],
                s.get("last_round_grounding", False),
                os.getenv("CAPTION_MASK_TRUNCATED") == "1",
                os.getenv("CAPTION_MASK_OVERTURN", "1") == "1",
            )
            row = dict(
                qid=q, kind=kind, Y=int(y), excluded=skip, logical=0, status="baseline"
            )
            rows.append(row)
            if skip or not any(ys) or all(ys) or len(s["images"]) < 3:
                continue
            try:
                cuts, masks = layout(s, tok, proto)
                for k in range(len(cuts)):
                    _, body, _ = suffix(tok, k, target)
                    if not body:
                        raise ValueError("missing answer")
            except (ValueError, KeyError, TypeError, AssertionError):
                row["status"] = "invalid_layout_or_answer"
                continue
            indices = []
            for k, cut in enumerate(cuts):
                ids = s["ids"][:cut]
                grid = s["grid"][: k + 1]
                # Scope cache to this single question. Pixel identity requires the
                # original file and the ordered, executed original-coordinate boxes.
                key = (
                    array("I", ids).tobytes(),
                    tuple(map(tuple, grid)),
                    tuple(map(tuple, s["env"].boxes[: k + 1])),
                    s["cap"],
                )
                if key not in cache:
                    cache[key] = len(req)
                    req.append((ids, grid, s["images"][: k + 1], k, target, s["cap"]))
                indices.append(cache[key])
            row.update(
                status="pending", logical=len(indices), indices=indices, masks=masks
            )
    return rows, req


def fill(rows, req, reader):
    slots = sorted(range(len(req)), key=lambda i: len(req[i][0]), reverse=True)
    vals = [None] * len(req)
    for start in range(0, len(slots), 128):
        ix = slots[start : start + 128]
        for j, v in zip(ix, reader([req[i] for i in ix]), strict=True):
            if v is None:
                continue
            prob, logp = v
            if not (0 <= prob <= 1 and math.isfinite(logp) and logp <= 0):
                continue
            if not math.isclose(math.exp(logp), prob, rel_tol=1e-12, abs_tol=1e-300):
                raise ArithmeticError("Gold and log Gold disagree")
            vals[j] = (float(prob), float(logp))
    for row in rows:
        if row["status"] == "pending":
            slots_used = row.pop("indices")
            g = [vals[i] for i in slots_used]
            if None in g:
                row.pop("masks")
                row["status"] = "missing_gold"
            else:
                row.update(
                    status="ready",
                    _slots=slots_used,
                    gold=[v[0] for v in g],
                    log_gold=[v[1] for v in g],
                )
    return vals.count(None)


@torch.inference_mode()
def prepare(engine, proc, proto, states, mm, n, *, exclude):
    from joint_credit import score_batch
    from path_credit import UNITS

    if n != 8 or os.environ.get("BG_BODY_READER") != "1":
        raise RuntimeError("expected BG synchronized G4 reader and natural G8")
    conflicting = (
        "CAPTION_PBRS_QS",
        "CAPTION_GAMMA_PBRS",
        "CAPTION_TCR_PBRS",
        "CAPTION_TREE_CREDIT",
        "CAPTION_SPIN_CREDIT",
        "CAPTION_BBOX_CREDIT",
        "CAPTION_PAIRED_CONTINUE",
        "CAPTION_NATIVE_TOOL",
        "CAPTION_SHADOW_COMMIT",
    )
    if (
        any(os.getenv(k) == "1" for k in conflicting)
        or os.getenv("CAPTION_MAX_CROPS") != "5"
        or os.getenv("CAPTION_SUCCESS_COST") != "0"
    ):
        raise RuntimeError("requires a v5.1 process arm without B0, B5")
    start = time.perf_counter()
    rows, req = plan(states, mm, proc.tokenizer, proto, exclude)
    stats = Counter()
    st = time.perf_counter()
    from sg_image_cache import ImageCache

    # One CPU cache per local rollout block. Never retain model outputs or weights.
    cache = ImageCache(proc.image_processor)
    skipped = fill(
        rows,
        req,
        lambda batch: score_batch(
            engine, proc, batch, stats, cache=cache, with_log=True
        ),
    )
    from lowres_credit import attach, read_history
    full = os.environ["FW_VARIANT"]=="full"
    if full:
        for r in rows:
            if r["status"]=="ready":
                r["indices_hd"]=r["_slots"]

    ld_stats = Counter()
    ld_start = time.perf_counter()
    count = attach(
        rows,
        req,
        lambda batch: score_batch(
            engine, proc, batch, ld_stats, cache=cache, with_log=True
        ),
    )
    ld_elapsed=time.perf_counter()-ld_start
    hs=Counter()
    start_hist=time.perf_counter()
    count_hist=read_history(rows, req, lambda batch: score_batch(
        engine,proc,batch,hs,cache=cache,with_log=True)) if full else 0
    for r in rows:
        r.pop("indices_hd",None)
    stats["batches"]+=hs["batches"]
    stats.update(
        dict(
            history_seconds=time.perf_counter()-start_hist,
            history_logical=count_hist,history_physical=hs["physical"],history_fallback=hs["mc_fallback"],
            ld_seconds=ld_elapsed,
            ld_requests=count,
            ld_physical=ld_stats["physical"],
            ld_fallback=ld_stats["mc_fallback"],
            g4_img_hits=cache.hits,
            g4_img_misses=cache.misses,
            g4_img_peak=cache.peak,
        )
    )
    stats["batches"] += ld_stats["batches"]
    del cache
    logical = sum(r["logical"] for r in rows)
    rank = torch.distributed.get_rank()
    rec = dict(
        rank=rank,
        requests=len(req),
        logical=logical,
        skipped=skipped,
        saved=logical - len(req),
        **stats,
        seconds_forward=time.perf_counter() - st,
        elapsed_s=time.perf_counter() - start,
        reader="rollout",
        gold_units=UNITS,
        short_backend="hf_sync",
        swapped=False,
        coverage=Counter(r["status"] for r in rows),
    )
    with (Path(os.environ["SHADOW_EVIDENCE"]) / f"gold_rank{rank}.jsonl").open(
        "a"
    ) as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")
    return rows, dict(
        joint_gold_s=rec["elapsed_s"],
        joint_requests=len(req),
        joint_skipped=skipped,
        joint_pruned=rec["saved"],
        joint_batches=stats["batches"],
    )
