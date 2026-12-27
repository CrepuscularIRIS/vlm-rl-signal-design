"""Strictly compare the two paired, complete panels after the scheduled evaluations."""

from pathlib import Path
from fractions import Fraction
from collections import defaultdict
import csv, json
import numpy as np

ROOT = Path(__file__).resolve().parent
TAG = "relative_immediate_51_20261226_v1"


def summarize(path, arm="RelativeImmediate", timing=False):
    with (ROOT / "families.csv").open() as f:
        fam = {u: (b, g) for u, b, g in csv.reader(f)}
    assert len(fam) == 8296
    if timing:
        delay_path=path.parent.parent/path.parent.name.replace(TAG,"relative_delay_51_20261225_v1")/path.name
        with delay_path.open() as f:
            delay={r['uid']:r for r in csv.DictReader(f)}
        assert delay.keys()==fam.keys()
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            b, g = fam.pop(row["uid"])
            assert b == row["benchmark"]
            a, r, c, d = [
                int(row[k])
                for k in (arm + "_correct", "B51_correct", arm + "_crops", "B51_crops")
            ]
            if timing:
                z=delay[row['uid']]
                assert z['benchmark']==b and int(z['B51_correct'])==r and int(z['B51_crops'])==d
                r,d=a,c
                a,c=int(z['RelativeDelay_correct']),int(z['RelativeDelay_crops'])
            assert a in (0, 1) and r in (0, 1)
            groups[b].append((a, r, c, d, g))
    assert not fam and len(groups) == 9
    rng = np.random.default_rng(20261225)
    draws = []
    table = {}
    v = Fraction()
    w = Fraction()
    for b, items in sorted(groups.items()):
        n = len(items)
        a, r, c, d = [sum(x[i] for x in items) for i in range(4)]
        v += Fraction(a, 9 * n)
        w += Fraction(r, 9 * n)
        gain = sum(x > y for x, y, *_ in items)
        loss = sum(x < y for x, y, *_ in items)
        table[b] = dict(
            n=n,
            correct=a,
            B51=r,
            delta_pp=100 * (a - r) / n,
            gain=gain,
            loss=loss,
            crops=c / n,
            B51_crops=d / n,
        )
        pairs = defaultdict(list)
        for x, y, _, _, g in items:
            pairs[g].append(x - y)
        z = np.array([(sum(xs), len(xs)) for xs in pairs.values()])
        raw = np.vstack(
            [z[rng.integers(len(z), size=(100, len(z)))].sum(axis=1) for _ in range(50)]
        )
        draws.append(raw)
    mat = np.stack(draws)
    macro = (mat[:, :, 0] / mat[:, :, 1]).mean(axis=0)
    micro = mat[:, :, 0].sum(axis=0) / mat[:, :, 1].sum(axis=0)
    total = lambda key: sum(x[key] for x in table.values())
    ci = lambda x: np.percentile(100 * x, [2.5, 97.5]).tolist()
    return dict(
        macro=float(v),
        B51_macro=float(w),
        macro_delta_pp=100 * float(v - w),
        delta_ci95_pp=ci(macro),
        micro=total("correct") / 8296,
        B51_micro=total("B51") / 8296,
        micro_delta_ci95_pp=ci(micro),
        gain=total("gain"),
        loss=total("loss"),
        exceeds_B51=v > w,
        mean_crops=sum(x["crops"] * x["n"] for x in table.values()) / 8296,
        B51_mean_crops=sum(x["B51_crops"] * x["n"] for x in table.values()) / 8296,
        by_benchmark=table,
    )


if __name__ == "__main__":
    scores = {}
    for name in ("B11", "B5"):
        d = ROOT.parent / f"eval_{TAG}_step51_formal_{name}"
        assert (d / "run.exit").read_text().strip() == "0" and json.loads(
            (d / "COMPLETION_RECEIPT.json").read_text()
        )["questions"] == 8296
        x = scores[name] = summarize(d / "paired_by_uid.csv")
        report = json.loads(
            (
                d / ("RESULTS.json" if name == "B11" else "COMPARISON_RESULTS.json")
            ).read_text()
        )
        for arm, key in [("RelativeImmediate", "macro"), ("B51", "B51_macro")]:
            assert abs(report["macro"][arm]["accuracy"] - x[key]) < 1e-10
    contrasts={}
    for budget in ("B11","B5"):
        path=ROOT.parent/f"eval_{TAG}_step51_formal_{budget}"/"paired_by_uid.csv"
        diff=summarize(path,timing=True)
        contrasts[budget]=dict(delay_minus_immediate_pp=diff["macro_delta_pp"],ci95_pp=diff["delta_ci95_pp"],
             gain=diff["gain"],loss=diff["loss"],mean_crops_delta=diff["mean_crops"]-diff["B51_mean_crops"])
    result = dict(timing=contrasts,
        decision="exceeds_B51_stop_for_review"
        if scores["B11"]["exceeds_B51"]
        else "stop_did_not_exceed_B51",
        no_further_runs=True,
        seed=20261225,
        bootstrap_replicates=5000,
        **scores,
    )
    with (ROOT / "decision.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["decision"])
