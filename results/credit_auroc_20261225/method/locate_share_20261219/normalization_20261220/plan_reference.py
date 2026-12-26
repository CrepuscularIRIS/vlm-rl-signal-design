"""Reproduce historical planning anchors from local K0 receipts. No model calls."""
import csv
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "hybrid_k0_eval_20261220"
raw = root / "raw" / "sg_hybrid_k0_20261219_v1"
panel, full = [json.loads((raw / f"K0Step{s}_B11.json").read_text()) for s in (8, 51)]
with (root / "vs_B51.csv").open() as f:
    paired = {r["uid"]: r for r in csv.DictReader(f)}
assert len(panel) == 1000 and len(full) == len(paired) == 8296
assert panel.keys() <= full.keys() == paired.keys()
assert all(panel[k]["benchmark"] == full[k]["benchmark"] == paired[k]["bench"] for k in panel)
assert all(full[k]["crops"] == int(paired[k]["Kn"]) for k in panel)
print("B11 fixed 1000: arm, mean, sixth, full")
for name, counts in [("K0@8", [panel[k]["crops"] for k in panel]),
                     ("K0@51", [full[k]["crops"] for k in panel]),
                     ("B51", [int(paired[k]["Bn"]) for k in panel])]:
    print(name, statistics.mean(counts), sum(c >= 6 for c in counts), counts.count(11))

with (root / "greedy" / "stage_gate.jsonl").open() as f:
    steps = [json.loads(line) for line in f]
assert [r["step"] for r in steps] == list(range(1, 52))
assert all(r["world"] == 4 for r in steps)
print("K0: step, wall hours in timing.step, GPU hours")
for n in (8, 16, 32, 51):
    h = sum(r["timing"]["step"] for r in steps[:n]) / 3600
    print(n, round(h, 3), round(h * 4, 3))
