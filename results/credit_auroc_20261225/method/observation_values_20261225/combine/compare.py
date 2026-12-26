from pathlib import Path
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
from measure import D, F, csv, keys, np, pd, auc, out, draws, ci

supply = []


def top(x, mode, target, scores, budget, ref):
    y = x[target].values.astype(float)
    i, n = pd.factorize(x.sha)
    w = draws(len(n))
    for s in [ref] + [c for c in scores if c != ref]:
        z = x[s].values
        bound = np.sort(z)[-budget]
        a = (z > bound).astype(float)
        a[z == bound] = (budget - a.sum()) / sum(z == bound)
        assert np.isclose(sum(a), budget)
        p = y @ a / budget
        den = w @ np.bincount(i, weights=a)
        b = (w @ np.bincount(i, weights=a * y)) / np.where(den > 0, den, np.nan)
        if s == ref:
            m = p
            bb = b
        lo, hi = ci(b - bb)
        supply.append(
            dict(
                panel=mode,
                target=target,
                n=len(x),
                budget=budget,
                score=s,
                ref=ref,
                nonzero=sum(z > 0),
                hits=y @ a,
                precision=p,
                d=p - m,
                lo=lo,
                hi=hi,
            )
        )


def pair(x, a, b, name):
    x[name + "Min"] = np.minimum(x[a], x[b])
    x[name + "Max"] = np.maximum(x[a], x[b])
    return [name + "Min", name + "Max"]


def main():
    a = csv(D / "all_scores.csv").sort_values(keys)
    gr = a.groupby(["uid", "rep"])
    a["c"] = gr.post.shift(-1)
    a["floor"] = a.iloc[::-1].groupby(["uid", "rep"]).post.cummin()
    a["floorN"] = a.groupby(["uid", "rep"]).floor.shift(-1)
    a = a[a.left > 0].copy()
    assert (
        (a.R <= a.A).all()
        and np.allclose(a.nextA, (a.c - a.post).clip(lower=0))
        and np.allclose(a.nextR, (a.floorN - a.post).clip(lower=0))
    )
    # Both differences share a common outcome and common units.
    a["net"] = (a.c - a.pre).clip(lower=0)
    a["guard"] = (a.c - np.maximum(a.pre, a.post)).clip(lower=0)
    a["optimist"] = (a.c - np.minimum(a.pre, a.post)).clip(lower=0)
    a["guardR"] = (a.floorN - np.maximum(a.pre, a.post)).clip(lower=0)
    a["optimistR"] = (a.floorN - np.minimum(a.pre, a.post)).clip(lower=0)
    a["avg"] = (a.net + a.nextA) / 2
    a["adjMin"] = np.minimum(a.A, a.nextA)
    a["adjMax"] = np.maximum(a.A, a.nextA)
    assert np.allclose(a.guard, np.minimum(a.nextA, a.net)) and np.allclose(
        a.optimist, np.maximum(a.nextA, a.net)
    )
    assert (
        (a.guardR <= a.nextR).all()
        and (a.guard <= a.nextA).all()
        and (a.guardR <= a.guard).all()
    )
    a["cappedMax"] = np.minimum(a.nextA, a.optimistR)
    assert np.allclose(np.minimum(a.nextA, a.optimist), a.nextA)
    a["jointMin"] = np.minimum(a.nextR, a.guard)
    assert (a.guardR <= a.jointMin).all()
    assert np.allclose(a.guardR, np.minimum(a.nextR, (a.floorN - a.pre).clip(lower=0)))
    frame = csv(D.parent / "gold_location_20261224/frame.csv").query("sample==True")
    z = (
        csv(F / "cases.csv")
        .query("k<4")
        .merge(frame[["id", "incl", "a"]], on="id", validate="m:1")
        .merge(a, on=keys + ["y"], validate="m:1")
    )
    assert (
        len(z) == 364
        and (z.fam == z.sha).all()
        and np.allclose(z.a, z.pre)
        and np.allclose(z.p, z.post)
        and np.allclose(z.b, z.c)
    )
    s = "nextA nextR net guard optimist guardR jointMin optimistR cappedMax avg adjMin adjMax".split()
    z["helps"] = z.free > 0
    z["hurts"] = z.free < 0
    z["mismatch"] = np.where(z.y == 1, z.hurts, z.helps)
    z["status"] = np.select(
        [z.nextA == 0, z.guard == 0, z.guard < z.nextA],
        ["no_rise", "only_refill", "part_refill"],
        default="full",
    )
    z[
        [
            "mode",
            "id",
            "uid",
            "rep",
            "k",
            "sha",
            "y",
            "pre",
            "post",
            "c",
            "floorN",
            "free",
            "status",
        ]
        + s
    ].to_csv(P / "windows.csv", index=False)
    z.groupby(["mode", "y", "status"]).agg(
        n=("free", "size"),
        families=("sha", "nunique"),
        help=("helps", "sum"),
        hurt=("hurts", "sum"),
        L=("free", "mean"),
        A=("nextA", "sum"),
        Q=("guard", "sum"),
        R=("nextR", "sum"),
        QR=("guardR", "sum"),
    ).to_csv(P / "groups.csv")
    for mode, r in z.groupby("mode"):
        for sub, g, t in [
            ("all", r, "helps"),
            ("success", r[r.y == 1], "hurts"),
            ("win", r[r.y == 1], "helps"),
            ("failure", r[r.y == 0], "helps"),
            ("nonzero", r[r.free != 0], "helps"),
            ("rise", r[r.nextA > 0], "helps"),
        ]:
            auc(mode + "_" + sub, g, t, s, ref="nextA")
            if sub in ("all", "success", "win", "failure"):
                for v in ["guard", "guardR"]:
                    top(
                        g,
                        mode + "_" + sub,
                        t,
                        [
                            "nextA",
                            "nextR",
                            "guard",
                            "guardR",
                            "optimist",
                            "jointMin",
                            "optimistR",
                            "cappedMax",
                        ],
                        int(sum(g[v] > 0)),
                        "nextA",
                    )
        auc(mode + "_all", r, "helps", s, "uid", ref="nextA")
        auc(mode + "_ipw", r, "helps", s, ipw=True, ref="nextA")
        auc(mode + "_ret", r, "helps", s, ref="nextR")
    x = (
        csv(D / "states.csv")
        .merge(a[keys + ["c", "floor"]], on=keys, validate="1:1")
        .query("k>1")
        .copy()
    )
    x["H"] = np.minimum(x.post, x.c)
    x["forward"] = (x.c - x.pre).clip(lower=0)
    x["CP"] = x.C.clip(lower=0)
    x["CPhalf"] = x.CP / 2
    x["EP"] = x.E.clip(lower=0)
    assert (x.R <= x.A).all() and np.allclose(x.R1, np.minimum(x.forward, x.A))
    small = (
        ["A", "R", "H", "R1"]
        + pair(x, "A", "H", "level")
        + pair(x, "A", "forward", "time")
    )
    assert np.allclose(x.timeMin, x.R1)
    s = (
        small
        + pair(x, "A", "CP", "cor")
        + pair(x, "A", "CPhalf", "scaledCor")
        + pair(x, "A", "EP", "elim")
        + pair(x, "R", "EP", "retElim")
    )
    # Per-cut comparator vs pre and old-pixel / gray substitutions on the same support.
    for name, r in [("MC", x[x.mc == 1]), ("VP", x[x.mc == 0])]:
        for t in ["instant", "keep", "y"]:
            auc(name, r, t, s if name == "MC" else small)
        auc(name, r, "keep", s if name == "MC" else small, "path")
        if name == "MC":
            auc("MC", r, "instant", s, "path")
            top(r, name, "keep", s, int(sum(r.R > 0)), "A")
            g = r.dropna(subset=["gray", "detail"]).copy()
            g["grayP"] = g.gray.clip(lower=0)
            g["oldP"] = g.detail.clip(lower=0)
            extra = pair(g, "A", "grayP", "gray") + pair(g, "A", "oldP", "old")
            for t in ["instant", "keep"]:
                auc("pixels", g, t, ["A", "R", "oldP", "grayP"] + extra)
    pd.DataFrame(out).to_csv(P / "auc.csv", index=False)
    pd.DataFrame(supply).to_csv(P / "supply.csv", index=False)


if __name__ == "__main__":
    main()
