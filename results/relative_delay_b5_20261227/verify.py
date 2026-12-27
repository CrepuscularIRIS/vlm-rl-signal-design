"""Run python verify.py from any directory. Add --write to regenerate tables."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parent
proof = json.loads((root / "receipts.json").read_text())
source = root / "paired.csv"
assert hashlib.sha256(source.read_bytes()).hexdigest() == proof["paired_sha256"]
with source.open() as f:
    rows = list(csv.DictReader(f))
arms = ["A51", "B51", "Immediate", "Delay", "PositiveDelay", "RelativeDelay"]
counts = dict(visualprobe_hard=106, vstar=191, treebench=405, o3bench=345,
              hrbench_8k=800, hrbench_4k=800, mme_lite=1919, mmmu_pro=1730,
              worldbench=2000, chartqa=2500, mmstar=1500)
nine = list(counts)[:9]
assert len(rows) == 12296 and [int(x["serial"]) for x in rows] == list(range(1, 12297))
panels = {b: [x for x in rows if x["benchmark"] == b] for b in counts}
assert {b: len(t) for b, t in panels.items()} == counts
for i, x in enumerate(rows):
    orig = x["benchmark"] in nine
    assert orig == (i < 8296) == bool(x["family"])
    assert x["panel"] == ("original9" if orig else "supplement")
    for arm in arms:
        for key, cap in (("correct", 1), ("crops", 5)):
            k = arm + "_" + key
            x[k] = int(x[k])
            assert 0 <= x[k] <= cap
        assert x[arm+"_strict_correct"] in (("",) if orig else ("0", "1"))

scores, pairs = [], []
for b, items in list(panels.items()) + [("original9", rows[:8296]), ("combined11", rows)]:
    n = len(items)
    for arm in arms:
        y = [x[arm+"_correct"] for x in items]
        c = [x[arm+"_crops"] for x in items]
        st = [int(x[arm+"_strict_correct"]) for x in items if x[arm+"_strict_correct"]]
        macro = ""
        if b not in counts:
            parts = [s["accuracy"] for s in scores if s["model"] == arm and
                     s["benchmark"] in (nine if b == "original9" else counts)]
            macro = sum(parts) / len(parts)
        scores.append(dict(benchmark=b, model=arm, n=n, correct=sum(y), accuracy=sum(y)/n,
                           macro=macro, mean_crops=sum(c)/n, zero=c.count(0), full5=c.count(5),
                           strict_correct=sum(st) if len(st)==n else ""))
        if arm == "RelativeDelay":
            continue
        d = [x["RelativeDelay_correct"]-v for x, v in zip(items, y)]
        dc = sum(x["RelativeDelay_crops"] for x in items)-sum(c)
        pairs.append(dict(benchmark=b, control=arm, n=n, gain=d.count(1), loss=d.count(-1),
                          net=sum(d), delta_pp=100*sum(d)/n, mean_crop_delta=dc/n,
                          full5_delta=sum(x["RelativeDelay_crops"]==5 for x in items)-c.count(5)))

rng = np.random.default_rng(proof["bootstrap_seed"])
draws = []
for b in sorted(nine):
    groups = {}
    for x in panels[b]:
        groups.setdefault(x["family"], []).append(x["RelativeDelay_correct"]-x["B51_correct"])
    z = np.array([(sum(values), len(values)) for values in groups.values()])
    draws.append(np.vstack([z[rng.integers(len(z), size=(100, len(z)))].sum(axis=1)
                            for _ in range(proof["replicates"] // 100)]))
mat = np.stack(draws)
macro = (mat[:, :, 0] / mat[:, :, 1]).mean(axis=0)
micro = mat[:, :, 0].sum(axis=0) / mat[:, :, 1].sum(axis=0)
for key, value in [("delta_ci95_pp", macro), ("micro_delta_ci95_pp", micro)]:
    np.testing.assert_allclose(np.percentile(100*value, [2.5, 97.5]), proof["B5"][key], atol=1e-10)
for s in scores:
    if s["benchmark"] == "original9" and s["model"] in ("B51", "RelativeDelay"):
        prefix = "B51_" if s["model"] == "B51" else ""
        for k, ref in (("macro", "macro"), ("accuracy", "micro"), ("mean_crops", "mean_crops")):
            assert abs(s[k] - proof["B5"][prefix+ref]) < 1e-10
for p in pairs:
    if p["control"] == "B51" and p["benchmark"] in nine + ["original9"]:
        ref = proof["B5"] if p["benchmark"] == "original9" else proof["B5"]["by_benchmark"][p["benchmark"]]
        assert all(p[k] == ref[k] for k in ["gain", "loss"])

for filename, table in [("scores.csv", scores), ("pairs.csv", pairs)]:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    if "--write" in sys.argv:
        (root / filename).write_text(out.getvalue())
    assert (root / filename).read_text() == out.getvalue()
print("OK: 12,296 rows, six models, 78 scores, 65 paired comparisons, 5,000 bootstrap draws")
