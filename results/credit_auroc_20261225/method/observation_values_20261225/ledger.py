from build import C, D, json, np, pd
import sys

sys.path.insert(0, str(D.parent / "positive_evidence_20261224"))
from credit import from_ledger

out = []
for f in sorted(
    (C / "pair_credit_log_20261224/raw/formal_v1_grpo").glob(
        "pair_credit_20261222_v1_*/cost_rollouts.jsonl"
    )
):
    arm = f.parent.name.split("_")[-1]
    rows = []
    for n, r in enumerate(map(json.loads, open(f)), 1):
        old = from_ledger(r, normalize=False)
        if old is None:
            continue
        g = np.array(r["fw"]["gold"])
        R = np.diff(np.minimum.accumulate(g[::-1])[::-1])
        A = np.array(old.gain)
        assert np.allclose(
            R, np.maximum(0, np.minimum.accumulate(g[:0:-1])[::-1] - g[:-1])
        )
        for label, z in [("A", A), ("R", R)]:
            d = np.r_[0, z[1:] * 0.25]
            c = z - d + np.r_[d[1:], 0]
            if label == "A":
                assert np.allclose(c, old.delayed)
            rows.append(
                (
                    label,
                    r["kind"],
                    len(z),
                    sum(z),
                    z[-1],
                    sum(z > 0),
                    sum(d),
                    c[0],
                    c[-1],
                    sum(c > 0),
                    sum(z) > 0,
                )
            )
    assert n == 103936
    x = pd.DataFrame(
        rows,
        columns="score kind T mass last active transfer firstD lastD activeD used".split(),
    )
    for group, g in [("all", x), *x.groupby("kind")]:
        for score, a in g.groupby("score"):
            q = a.sum(numeric_only=True)
            out.append(
                dict(
                    arm=arm,
                    kind=group,
                    score=score,
                    eligible=len(a),
                    used=q.used,
                    positions=q["T"],
                    active=q.active,
                    mass=q.mass,
                    transfer=q.transfer,
                    last=q["last"] / q.mass,
                    lastD=q.lastD / q.mass,
                    firstD=q.firstD / q.mass,
                    activeD=q.activeD,
                )
            )
z = pd.DataFrame(out)
z.to_csv(D / "ledger.csv", index=False)
print(z.query("kind=='all'").round(4).to_string(index=False))
