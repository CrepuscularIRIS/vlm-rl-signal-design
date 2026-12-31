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
from trace_reader import queries, replay


def plan(states, mm, tok, proto, exclude, score):
    from reward_caption import compute_score
    from pbrs_qs import quiet_probe_reward

    if len(states) != len(mm) or len(states) % 8:
        raise ValueError("incomplete G8")
    rows = []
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
        skip = [
            exclude(s["terminal"], s.get("last_round_grounding", False), True, True)
            for s in group
        ]
        assert len(ys) == 8 and all(y in (0, 1) for y in ys)
        valid = {int(y) for y, x in zip(ys, skip) if not x}
        seen = {}
        initial = None
        for s, y, x in zip(group, ys, skip, strict=True):
            row = dict(
                qid=q, kind=kind, Y=int(y), excluded=x, logical=0, status="baseline"
            )
            rows.append(row)
            if x or len(valid) != 2 or len(s["images"]) < 2:
                continue
            try:
                cuts, masks = layout(s, tok, proto)
                probes = queries(tok, target, cuts, s["cap"])
            except OverflowError:
                row["status"] = "context_limit"
                continue
            except (ValueError, KeyError, TypeError, AssertionError):
                row["status"] = "invalid_layout_or_answer"
                continue
            ids = s["ids"][: cuts[-1]]
            assert ids[: cuts[0]] == group[0]["ids"][: group[0]["initial_length"]]
            # Keys are scoped to one question with one source image and target.
            key = (
                array("I", ids).tobytes(),
                tuple(cuts),
                tuple(map(tuple, s["grid"])),
                tuple(map(tuple, s["env"].boxes)),
            )
            if key not in seen:
                logs = score(ids, cuts, s["images"], s["grid"], probes, initial)
                initial = logs["real"][0]
                seen[key] = (logs["real"], logs["mask"][1:])
            real, masked = seen[key]
            assert len(real) == len(cuts) == len(masked) + 1
            row.update(
                status="ready",
                logical=len(real) + len(masked),
                masks=masks,
                gold=list(map(math.exp, real)),
                masked=list(map(math.exp, masked)),
                log_gold=real,
                log_masked=masked,
            )
    return rows


@torch.inference_mode()
def prepare(engine, proc, proto, states, mm, n, *, exclude):
    import body_reader
    from sg_image_cache import ImageCache
    from path_credit import settings, UNITS

    settings()
    assert (
        n == 8
        and os.environ["CAPTION_MAX_CROPS"] == "5"
        and body_reader._MODEL is not None
    )
    assert all(
        os.getenv(k) == "1"
        for k in (
            "BG_BODY_READER",
            "CAPTION_MASK_TRUNCATED",
            "CAPTION_MASK_OVERTURN",
            "CAPTION_EXCLUDE_GROUP_STATS",
        )
    )
    assert not any(
        os.getenv("CAPTION_" + k) == "1"
        for k in (
            "PBRS_QS",
            "GAMMA_PBRS",
            "TCR_PBRS",
            "TREE_CREDIT",
            "SPIN_CREDIT",
            "BBOX_CREDIT",
            "PAIRED_CONTINUE",
            "NATIVE_TOOL",
            "SHADOW_COMMIT",
        )
    )
    start = time.perf_counter()
    cache = ImageCache(proc.image_processor)
    stats = Counter(dict(real_reads=0, mask_reads=0, prefills=0))

    def score(ids, cuts, images, grid, probes, initial):
        return replay(
            body_reader._MODEL,
            proc,
            ids,
            cuts,
            images,
            grid,
            probes,
            cache,
            stats,
            initial=initial,
        )

    rows = plan(states, mm, proc.tokenizer, proto, exclude, score)
    rank = torch.distributed.get_rank()
    logical = sum(r["logical"] for r in rows)
    requests = stats["real_reads"] + stats["mask_reads"]
    skipped = sum(r["status"] == "context_limit" for r in rows)
    assert 0 <= requests <= logical
    rec = dict(
        rank=rank,
        logical=logical,
        requests=requests,
        saved=logical - requests,
        skipped=skipped,
        **stats,
        reader="rollout",
        backend="hf_sync_kv",
        swapped=False,
        gold_units=UNITS,
        elapsed_s=time.perf_counter() - start,
        coverage=Counter(r["status"] for r in rows),
        cache_hits=cache.hits,
        cache_misses=cache.misses,
        cache_peak=cache.peak,
    )
    with (Path(os.environ["SHADOW_EVIDENCE"]) / f"gold_rank{rank}.jsonl").open(
        "a"
    ) as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")
    return rows, dict(
        joint_gold_s=rec["elapsed_s"],
        joint_requests=requests,
        joint_skipped=skipped,
        joint_pruned=logical - requests,
        joint_batches=stats["prefills"],
    )
