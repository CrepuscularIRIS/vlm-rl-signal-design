"""Keep total acquisition unchanged. Delay at most 25% of each gain exactly once."""

from compare import P, np, pd, csv, draws, ci
from build import C, D, json


def offline():
    out = []
    for f in sorted(
        (C / "pair_credit_log_20261224/raw/formal_v1_grpo").glob(
            "pair_credit_20261222_v1_*/cost_rollouts.jsonl"
        )
    ):
        arm = f.parent.name.split("_")[-1]
        rows = []
        for n, r in enumerate(map(json.loads, open(f)), 1):
            if (
                r["Y"] != 1
                or r["raw_all"]
                or r["excluded"]
                or r["C"] < 2
                or r.get("fw_status") != "ready"
                or not r.get("fw")
            ):
                continue
            g = np.array(r["fw"]["gold"])
            foo = np.minimum.accumulate(g[::-1])[::-1]
            A = np.maximum(np.diff(g), 0)
            a, b, c = g[:-2], g[1:-1], g[2:]
            retention = np.maximum(0, foo[2:] - b)
            guard = np.maximum(0, c - np.maximum(a, b))
            guardR = np.maximum(0, foo[2:] - np.maximum(a, b))
            cap = np.minimum(A[1:], np.maximum(0, foo[2:] - np.minimum(a, b)))
            q = np.stack([A[1:], retention, guard, guardR, cap])
            assert (q <= A[1:]).all()
            tr = 0.25 * q
            new = np.tile(A, (len(q), 1))
            new[:, :-1] += tr
            new[:, 1:] -= tr
            assert (new >= 0).all() and np.allclose(new.sum(1), sum(A))
            rows.append(
                np.column_stack(
                    [new.sum(1), tr.sum(1), new[:, 0], new[:, -1], (tr > 0).sum(1)]
                )
            )
        assert n == 103936
        ref = (
            csv(D / "ledger.csv").query("arm==@arm & kind=='all' & score=='A'").iloc[0]
        )
        t = np.sum(rows, axis=0)
        assert (
            len(rows) == ref.eligible
            and np.isclose(t[0, 0], ref.mass)
            and np.isclose(t[0, 1], ref.transfer)
        )
        for name, (mass, s, h, l, num) in zip(
            ["nextA", "nextR", "guard", "guardR", "cappedMax"], t
        ):
            out.append(
                dict(
                    arm=arm,
                    score=name,
                    n=len(rows),
                    mass=mass,
                    transfer=s,
                    first=h / mass,
                    last=l / mass,
                    donors=num,
                )
            )
    pd.DataFrame(out).to_csv(P / "allocation.csv", index=False)


def exposure():
    x = csv(P / "windows.csv").query("y==1")
    out = []
    for mode, g in x.groupby("mode"):
        i, n = pd.factorize(g.sha)
        w = draws(len(n))
        for s in ["nextA", "nextR", "guard", "guardR", "cappedMax"]:
            z = g[s].values
            for tag, y in [
                ("harm", (g.free < 0).values),
                ("help", (g.free > 0).values),
                ("L", g.free.values),
            ]:
                den = w @ np.bincount(i, weights=z)
                b = w @ np.bincount(i, weights=z * y) / np.where(den == 0, np.nan, den)
                est = z @ y / z.sum()
                if s == "nextA":
                    if tag == "harm":
                        base = {}
                    base[tag] = est, b
                v, bb = base[tag]
                lo, hi = ci(b - bb)
                out.append(
                    dict(
                        mode=mode,
                        score=s,
                        n=len(g),
                        target=tag,
                        mean=est,
                        d=est - v,
                        dl=lo,
                        dh=hi,
                    )
                )
    pd.DataFrame(out).to_csv(P / "exposure.csv", index=False)


if __name__ == "__main__":
    exposure()
    offline()
