"""Archived kernel times. Never present these as measured training wall time."""

import json, statistics
from pathlib import Path
from collections import defaultdict
from math import fsum

root = Path("../../../method/visual_trace_20261231_v1")
by_q = defaultdict(list)
for f in sorted(root.glob("VIII?.jsonl")):
    for r in map(json.loads, f.open()):
        by_q[r["uid"]].append(r)
assert len(by_q) == 74 and all(len(g) == 8 for g in by_q.values())
cost = []
prefills = []
naive = []
masks = []
prep = []
visual = []
for group in by_q.values():
    if len({x["Y"] for x in group}) == 1:
        continue
    seen = False
    for r in group:
        if not r["crops"]:
            continue
        rows = r["rows"]
        prefills.append(rows[-1]["n"])
        naive.append(sum(x["n"] * (1 + int(x["t"] > 0)) for x in rows))
        prep.append(r["prepare_s"])
        visual.append(r["prefill_s"])
        masks.append(sum(x.get("mask_s", 0.0) for x in rows))
        cost.append(
            r["prefill_s"]
            + masks[-1]
            + sum(x["read_s"] for x in rows if x["t"] or not seen)
        )
        seen = True
assert len(cost) == 408
d = Path("private/formal_v1_grpo/rd8b_b0_51_20261229_v1")
old = list(map(json.loads, (d / "stage_gate.jsonl").open()))
old_cost = list(map(json.loads, (d / "cost_steps.jsonl").open()))
base = fsum(x["timing"]["step"] - x["estimated_gold_critical_s"] for x in old)
assert len(old) == len(old_cost) == 51
n = sum(x["eligible"] for x in old_cost)
Z = statistics.mean(cost)
print(
    json.dumps(
        dict(
            paths=len(cost),
            naive_prefix_tokens=sum(naive),
            reused_prefix_tokens=sum(prefills),
            prefill_token_saving=1 - sum(prefills) / sum(naive),
            mean_core_s=Z,
            mean_prefill_s=statistics.mean(visual),
            mean_mask_s_per_path=statistics.mean(masks),
            mean_separate_prepare_s=statistics.mean(prep),
            old_eligible=n,
            old_measured_h=sum(x["timing"]["step"] for x in old) / 3600,
            old_except_reader_h=base / 3600,
            hypothetical_4gpu_perfect_balance_h={
                f"{p:.3f}_paths_per_step": (base + 51 * p * Z / 4) / 3600
                for p in [n / 51, 103936 / 51 * 408 / 592, 103936 / 51]
            },
        ),
        indent=2,
    )
)
