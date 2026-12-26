from build import D, F, csv, keys, np, pd
from functools import lru_cache
from scipy.stats import rankdata

N = 5000


@lru_cache(maxsize=100)
def draws(n):
    return (
        np.random.default_rng(20261225)
        .multinomial(n, [1 / n] * n, size=N)
        .astype(float)
    )


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


out = []
reliability = []
supply = []
common = "A R R1 cap dp log end late post".split()
mc = common + "C E odds".split()


def auc(panel, x, target, scores=mc, match=None, ipw=False, ref="A"):
    x = x.reset_index(drop=True)
    assert x[scores + [target]].notna().all().all()
    y = x[target].astype(int).values
    assert set(y) == {0, 1}, (panel, target, set(y))
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(1 - y)
    i = np.repeat(pos, len(neg))
    j = np.tile(neg, len(pos))
    if match:
        mask = x[match].values[i] == x[match].values[j]
        i, j = i[mask], j[mask]
    assert len(i)
    f, n = pd.factorize(x.sha)
    n = len(n)
    w = draws(n)
    wt = np.ones(len(i))
    if ipw:
        v = x.incl.values
        wt = 1 / (v[i] * v[j])
        wt[wt == 16] = 216 * 215 / (54 * 53)

    def boot(s):
        mat = np.bincount(f[i] * n + f[j], weights=s * wt, minlength=n * n).reshape(
            n, n
        )
        if match in ("path", "uid", "sha"):
            assert (f[i] == f[j]).all()
            return w @ np.diag(mat)
        return ((w @ mat) * w).sum(1)

    den = boot(1)
    ok = den > 0
    for score in [ref] + [s for s in scores if s != ref]:
        z = x[score].to_numpy(float)
        h = 0.5 + 0.5 * np.sign(z[i] - z[j])
        m = np.average(h, weights=wt)
        b = boot(h)[ok] / den[ok]
        if not match and not ipw:
            assert np.isclose(
                m, (rankdata(z)[pos].sum() - len(pos) * (len(pos) + 1) / 2) / len(i)
            )
        if score == ref:
            base = m
            bb = b
        lo, hi = ci(b)
        dl, dh = ci(b - bb)
        out.append(
            dict(
                panel=panel,
                target=target,
                match=match or "any",
                score=score,
                ref=ref,
                n=len(x),
                pos=len(pos),
                fam=n,
                paired_fam=len(set(f[i]) | set(f[j])),
                pairs=len(i),
                ties=np.average(h == 0.5, weights=wt),
                auc=m,
                lo=lo,
                hi=hi,
                d=m - base,
                dl=dl,
                dh=dh,
                boots=sum(ok),
            )
        )


def repeat(panel, x, a, b):
    x = x.dropna(subset=[a, b])
    f, n = pd.factorize(x.sha)
    n = len(n)
    k = np.bincount(
        f * 4 + 2 * x[a].astype(int) + x[b].astype(int), minlength=4 * n
    ).reshape(n, 4)

    def stats(v):
        d, c, b, a = v.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array(
                [
                    (a + d) / (a + b + c + d),
                    2 * a / (2 * a + b + c),
                    2 * (a * d - b * c) / ((a + b) * (b + d) + (a + c) * (c + d)),
                    a / (a + b),
                    a / (a + b + c),
                ]
            )

    row = dict(panel=panel, label=a, repeat=b, n=len(x), fam=n)
    row.update(zip(["nn", "np", "pn", "pp"], k.sum(0)))
    for t, v, r in zip(
        ["agreement", "pos_agree", "kappa", "repeat_pos", "jaccard"],
        stats(k.sum(0)),
        stats(draws(n) @ k),
    ):
        row[t] = v
        row[t + "_lo"], row[t + "_hi"] = ci(r)
    reliability.append(row)


def pick(panel, x):
    # Match the number of selected positions. Fractional weighting only at tied A cutoff.
    n = sum(x.R > 0)
    z = x.A.values
    cut = np.sort(z)[-n]
    w = (z > cut).astype(float)
    w[z == cut] = (n - w.sum()) / sum(z == cut)
    f, g = pd.factorize(x.sha)
    v = draws(len(g))

    def est(a):
        num = v @ np.bincount(f, weights=x.keep * a)
        den = v @ np.bincount(f, weights=a)
        return np.average(x.keep, weights=a), num / np.where(den, den, np.nan)

    r, b = est((x.R > 0).astype(float))
    a, h = est(w)
    lo, hi = ci(b - h)
    supply.append(
        dict(
            panel=panel,
            n=len(x),
            fam=len(g),
            A=sum(z > 0),
            R=n,
            hit=sum((x.R > 0) & (x.keep == 1)),
            keep=sum(x.keep),
            precisionR=r,
            precisionA_top=a,
            delta=r - a,
            lo=lo,
            hi=hi,
        )
    )


def main():
    x = csv(D / "states.csv").query("k>=2").copy()
    for typ, v in [("MC", x[x.mc == 1]), ("VP", x[x.mc == 0])]:
        s = mc if typ == "MC" else common
        g = v[v.left > 0].copy()
        for t in [
            "keep",
            "instant",
            "finish",
            "robust",
            "recover",
            "nextup",
            "fwd",
            "y",
        ]:
            auc(typ, g, t, s)
        for j in ["path", "uid", "left", "before"]:
            auc(typ, g, "keep", s, j)
        for label, q in [
            ("pos", "A>0"),
            ("success", "y==1"),
            ("failure", "y==0"),
            ("valid", "valid==1"),
            ("gain", "instant==1"),
            ("long", "left>=2"),
            ("short", "left==1"),
            ("possible", "before<4"),
        ]:
            auc(typ + "_" + label, g.query(q), "keep", s)
        auc(typ + "_all", v, "keep", s)
        auc(
            typ + "_held",
            g.query("left>=2"),
            "held",
            [a for a in s if a not in ["R", "end", "cap", "late"]],
        )
        auc(
            typ + "_held", g.query("left>=2"), "held", ["A", "R1", "dp", "post"], "path"
        )
        for t in ["instant", "keep", "finish"]:
            repeat(typ, g, t + "1", t + "2")
        for t in ["repI", "repR"]:
            repeat(typ, g, t + "0", t + "1")
        pick(typ, g)
        if typ == "MC":
            for j, h in g.groupby("bench"):
                auc(j, h, "keep")
            for t in ["instant", "keep"]:
                auc(
                    "pixels",
                    g.dropna(subset=["gray", "detail"]),
                    t,
                    mc + ["gray", "detail", "p_resid"],
                )
            r = g.query("beforeParsed==1 & afterParsed==1 & tie==0 & beforeErr>0")
            for t in ["eliminate", "clear", "instant"]:
                auc("oldwrong", r, t)
            auc("correction", g.query("before<=1"), "recover")
            auc("correction", g.query("before<=1"), "instant")
            auc("wrongtop", g.query("wrongtop==1"), "instant")
            auc("MC", g, "instant", mc, "path")
            for tag, sel in [("all", g), ("pos", g[g.A > 0]), ("success", g[g.y == 1])]:
                auc(
                    "strong_" + tag,
                    sel,
                    "keep",
                    ["A", "R", "cap", "R1", "dp", "end", "log", "odds"],
                    ref="cap",
                )
            # Test persistent improvements after holding current strength and measured jump fixed.
            g["block"] = g.left * 100 + g.before * 10 + g.after
            auc("MC", g[g.instant == 1], "keep", mc, "block")
            auc("MC_pos", g[g.A > 0], "keep", mc, "path")
    natural()
    for name, rows in [("auc", out), ("repeat", reliability), ("supply", supply)]:
        pd.DataFrame(rows).to_csv(D / (name + ".csv"), index=False)
        print(name, len(rows))


def natural():
    a = csv(D / "all_scores.csv")
    frame = csv(D.parent / "gold_location_20261224/frame.csv").query("sample==True")
    z = (
        csv(F / "cases.csv")
        .merge(frame[["id", "incl", "state", "a"]], on="id", validate="m:1")
        .merge(a, on=keys + ["y"], validate="m:1")
    )
    assert (
        len(z) == 400
        and (z.sha == z.fam).all()
        and np.allclose(z.p, z.post)
        and np.allclose(z.a, z.pre)
    )
    assert (z.depth == z.length).all() and np.allclose(z.b - z.p, z.net2 - z.dp)
    assert np.allclose(z.free, z.free_real_y - z.free_swap_y)
    z = z[z.k < 4].copy()
    s = mc + ["nextA", "nextR", "U", "echo", "net2"]
    for mode, r in z.groupby("mode"):
        assert len(r) == 182
        r = r.copy()
        r["helps"] = r.free > 0
        r["hurts"] = r.free < 0
        r["forceplus"] = r.force > 0
        r["sensitive"] = r.free != 0
        r["high"] = r.free_real_y > 0.5
        for t in ["helps", "sensitive", "forceplus", "high"]:
            auc(mode, r, t, s)
        auc(mode + "_ipw", r, "helps", s, ipw=True)
        auc(mode + "_nonzero", r[r.free != 0], "helps", s)
        auc(mode + "_success", r[r.y == 1], "hurts", s)
        auc(mode + "_failure", r[r.y == 0], "helps", s)
        auc(mode, r, "helps", s, "uid")
    h = csv(F / "deep_states.csv")[["id", "state", "QC", "S", "nc"]].merge(
        z[z["mode"] == "actor"], on=["id", "state"], validate="1:1"
    )
    print("deep (k<4)", len(h))
    h["benefit"] = h.QC > h.S
    h["high"] = h.QC > 0.5
    for t in ["benefit", "high"]:
        for j in [None, "uid"]:
            auc("continue", h, t, s, j)
    # An original gain need not survive independent natural suffixes.
    h = h.dropna(subset=["before"]).copy()
    h["better"] = h.QC > h.before / 4
    auc("continue_pre", h, "better", s)
    auc("continue_pre", h, "better", s, "uid")


if __name__ == "__main__":
    main()
