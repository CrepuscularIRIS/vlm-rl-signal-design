"""Compare two F4 panels over identical state windows, post-hoc."""

from measure import D, csv, np, pd, auc, out, repeat, reliability, ci, draws


def kappas(x, a, b):
    f, g = pd.factorize(x.sha)
    n = len(g)
    k = np.bincount(
        f * 4 + 2 * x[a].astype(int) + x[b].astype(int), minlength=4 * n
    ).reshape(n, 4)

    def kap(v):
        d, c, b, a = v.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2 * (a * d - b * c) / ((a + b) * (b + d) + (a + c) * (c + d))

    return kap(k.sum(0)), kap(draws(n) @ k)


def main():
    x = csv(D / "states.csv")
    g = x.query("mc==1 & k>=2 & left>=2").copy()
    gr = x.groupby("path")
    g["shortmin"] = np.minimum(g.post, gr.post.shift(-1).loc[g.index])
    g["nextG"] = gr.post.shift(-1)
    g["prev"] = gr.post.shift(1)
    g["h2"] = gr.after.shift(-1)
    g["v1"] = gr.before.shift(-1)
    g["v2"] = gr.before.shift(-2)
    g["baseline_alt"] = gr.after.shift(1)
    assert g[["after", "h2", "v1", "v2"]].notna().all().all()
    g["pair"] = g[["after", "h2"]].min(axis=1)
    g["altpair"] = g[["v1", "v2"]].min(axis=1)
    g["preG"] = g.pre
    assert np.allclose(g.prev, g.pre)
    for a in [2, 3, 4]:
        g["stable" + str(a)] = g.pair >= a
        g["alt" + str(a)] = g.altpair >= a
        repeat("two", g, "stable" + str(a), "alt" + str(a))
    h = g[g.k >= 3].copy()
    assert (h.repR0 == (h.pair > h.baseline_alt)).all() and (
        h.repR1 == (h.altpair > h.before)
    ).all()
    # Levels are defined on two states, gains use the preceding state as well.
    for t in ["stable3", "repR0", "repR1"]:
        auc("three", h, t, ["post", "shortmin", "A", "R1"], ref="post")
    u, v = kappas(h, "stable3", "alt3")
    a, b = kappas(h, "repR0", "repR1")
    lo, hi = ci(v - b)
    pd.DataFrame(
        [
            dict(
                n=len(h),
                fam=h.sha.nunique(),
                level=u,
                gain=a,
                d=u - a,
                lo=lo,
                hi=hi,
                valid=np.isfinite(v - b).sum(),
            )
        ]
    ).to_csv(D / "paired_kappa.csv", index=False)
    for tag, r in [
        ("all", g),
        ("observed", g[g.after >= 3]),
        ("confirmed", g[(g.after >= 3) & (g.v1 >= 3)]),
        ("low_pre", g[g.before < 3]),
    ]:
        for t in ["stable3", "alt3"]:
            for j in [None, "uid"]:
                auc(
                    tag,
                    r,
                    t,
                    ["post", "preG", "shortmin", "nextG", "A", "R1", "late"],
                    j,
                    ref="post",
                )
    # Two-step stability in each independent panel, restricted to prior low pre F4, or high.
    for tag, r in [("lowpre", g[g.before < 3]), ("highpre", g[g.before >= 3])]:
        repeat(tag, r, "stable3", "alt3")
    # Cross-panel agreement after requiring a low preceding state independently.
    h["new0"] = (h.baseline_alt < 3) & h.stable3
    h["new1"] = (h.before < 3) & h.alt3
    repeat("new", h, "new0", "new1")
    pd.DataFrame(reliability).to_csv(D / "paired_repeat.csv", index=False)
    o = pd.DataFrame(out)
    o.to_csv(D / "paired_auc.csv", index=False)
    print(
        o.query(
            "score in ['post','shortmin'] & target in ['stable3','alt3'] & match=='any'"
        )[
            [
                "panel",
                "target",
                "n",
                "pos",
                "paired_fam",
                "score",
                "auc",
                "lo",
                "hi",
                "d",
                "dl",
                "dh",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(reliability)[
            [
                "panel",
                "label",
                "n",
                "fam",
                "nn",
                "np",
                "pn",
                "pp",
                "agreement",
                "pos_agree",
                "kappa",
                "kappa_lo",
                "kappa_hi",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
