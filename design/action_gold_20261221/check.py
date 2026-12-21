"""Check the published aggregates. Bootstrap intervals require the original paired records."""
import json
from math import isclose
from pathlib import Path
from statistics import mean

data = json.loads(Path(__file__).with_name("step8.json").read_text())
rows = list(data["bench"].values())
micro = data["micro"]
assert len(rows) == 9 and sum(r["n"] for r in rows) == micro["n"] == 1000
assert data["metrics_order"] == ["accuracy", "mean_crops", "sixth", "full11"]
for r in rows + [micro]:
    assert r["experiment_totals"][0] - r["reference_totals"][0] == r["wins"] - r["losses"]
for t in ["wins", "losses"]:
    assert sum(r[t] for r in rows) == micro[t]
assert (micro["wins"], micro["losses"]) == (110, 108)
for side, expected in [("reference", [498, 2662, 97, 4]), ("experiment", [500, 2426, 72, 3])]:
    for i, metric in enumerate(data["metrics_order"]):
        counts = [r[side + "_totals"][i] for r in rows]
        assert sum(counts) == micro[side + "_totals"][i] == expected[i]
        assert isclose(sum(counts) / 1000, micro["metrics"][metric][side])
        macro = mean(c / r["n"] for c, r in zip(counts, rows))
        assert isclose(macro, data["macro"][metric][side])
    print(side, expected, "macro", round(data["macro"]["accuracy"][side], 6))
print("paired wins/losses", micro["wins"], micro["losses"])
