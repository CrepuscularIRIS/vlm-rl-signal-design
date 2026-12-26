"""Fixed SG51 ledger, CPU arithmetic only. No rollout or outcome estimation."""
import itertools
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "ideaspark_run/condition-continue-credit"
sys.path.insert(0, str(root / "sg_hybrid_20261219_v1/runtime/formal_v1/code_grpo"))
import path_credit as pc

source = root / "sg51_mentor_20261219/raw/formal_v1_grpo/signed_gold_q4b_20261218_v1/cost_rollouts.jsonl"
pairs = [("SG", "ProbK0"), ("HybridPeak", "HybridK0"), ("SG", "HybridK0"), ("ProbK0", "HybridK0")]
counts = defaultdict(Counter)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def compare(step, rows):
    assert len(rows) == 8 and len({(x["kind"], x["qid"]) for x in rows}) == 1
    raw = defaultdict(list)
    base, logged, delta, touched = [], [], [], []
    for row in rows:
        f = row.get("fw")
        if not f:
            continue
        g, k = f["gold"], row["kind"]
        assert min(g) > 0
        args = dict(gold=g, band=pc.BANDS[k], log_gold=list(map(math.log, g)), kind=k)
        peak = pc.trajectory(rho=.25, **args)
        zero = pc.trajectory(rho=0., **args)
        assert peak["probability_share"] == f["share"] and zero["r"] == peak["progress"]
        raw["SG"].extend(f["r"])
        raw["ProbK0"].extend(f["S"])
        raw["HybridPeak"].extend(peak["r"])
        raw["HybridK0"].extend(zero["r"])
        base.extend([f["base"]] * row["C"])
        logged.extend(f["z"])
        delta.extend(f["actual_delta"])
        touched.extend(v > 0 or (i > 0 and f["share"][i-1] > 0) for i,v in enumerate(f["share"]))
    if not base:
        return
    z = {k: pc.normalize(v)["z"] for k,v in raw.items()}
    adv = {k: [f32(a+b) for a,b in zip(base,v,strict=True)] for k,v in z.items()}
    assert z["SG"] == logged and [a-b for a,b in zip(adv["SG"],base,strict=True)] == delta
    if step == 1:
        return
    for a,b in pairs:
        c = Counter(total=len(base), involved=sum(touched))
        for i in range(len(base)):
            d = abs(z[a][i]-z[b][i])
            flip = adv[a][i]*adv[b][i] < 0
            c["raw_changed"] += abs(raw[a][i]-raw[b][i]) > 1e-10
            c["z_changed"] += d > 1e-7
            c["z_abs_change_ge_0.1"] += d >= .1
            c["adv_cross"] += flip
            c["cross_on_involved"] += flip and touched[i]
        for phase in ["2-51"] + (["2-8"] if step <= 8 else []):
            counts[phase+" "+a+" to "+b].update(c)


with source.open() as f:
    for (step,_),rows in itertools.groupby(map(json.loads,f),key=lambda x:(x["step"],x["uid"])):
        compare(step,list(rows))
assert counts["2-51 SG to HybridK0"]["total"] == 188643
print(json.dumps(counts, indent=2))
