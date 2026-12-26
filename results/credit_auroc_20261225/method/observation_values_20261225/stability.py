"""Post-hoc, absolute answerability vs changes. Do not use as local action credit."""

from measure import D, F, csv, keys, np, pd, auc, out, repeat, reliability


def main():
    x = csv(D / "states.csv")
    g = x.query("mc==1 & k>=2 & left>=1").copy()
    post = x.groupby("path").post
    g["floor"] = x.iloc[::-1].groupby("path").post.cummin()
    g["endG"] = post.transform("last")
    g["shortmin"] = np.minimum(g.post, post.shift(-1).loc[g.index])
    g["preG"] = g.pre
    g["high"] = g.after >= 3
    g["stable"] = g.lowCount >= 3
    g["finalhigh"] = g.lastCount >= 3
    g["heldhigh"] = x.groupby("path").after.shift(-2).loc[g.index] >= 3
    g["alt"] = x.groupby("path").before.shift(-1).loc[g.index]
    g["altHigh"] = g.alt >= 3
    g["next"] = x.groupby("path").after.shift(-1).loc[g.index]
    g["next_alt"] = x.groupby("path").before.shift(-2).loc[g.index]
    g["keepHigh"] = g.high & (g.next >= 3)
    g["altKeepHigh"] = g.altHigh & (g.next_alt >= 3)
    s = ["preG", "post", "shortmin", "floor", "endG", "R", "A", "late"]
    for t in ["stable", "high", "finalhigh", "y"]:
        for j in (
            [None, "uid", "path"] if t not in ("y", "finalhigh") else [None, "uid"]
        ):
            auc("level", g, t, s, j, ref="post")
    for tag, v in [("high", g[g.high]), ("confirmed", g[g.high & g.altHigh])]:
        auc(tag, v, "stable", s, ref="post")
    h = g[g.left >= 2]
    for j in [None, "uid", "path"]:
        auc(
            "level_held",
            h,
            "heldhigh",
            ["preG", "post", "shortmin", "R1", "A", "late"],
            j,
            ref="post",
        )
    for tag, v in [("any", g), ("two", h), ("three", h[h.k >= 3])]:
        repeat(tag, v, "high", "altHigh")
        if tag != "any":
            repeat(tag, v, "keepHigh", "altKeepHigh")
    # Among two independently high readings now, repeat the later high decision.
    repeat("confirmed", h[h.high & h.altHigh], "keepHigh", "altKeepHigh")
    for mode, r in (
        csv(F / "cases.csv")
        .merge(csv(D / "all_scores.csv"), on=keys + ["y"], validate="m:1")
        .query("k<4")
        .groupby("mode")
    ):
        r = r.copy()
        full = csv(D / "all_scores.csv")
        full["floor"] = full.iloc[::-1].groupby(["uid", "rep"]).post.cummin()
        r = r.merge(full[keys + ["floor"]], on=keys, validate="1:1")
        r["high"] = r.free_real_y > 0.5
        r["helps"] = r.free > 0
        for t in ["high", "helps"]:
            auc(mode, r, t, ["post", "floor", "A", "R", "late"], ref="post")
    o = pd.DataFrame(out)
    z = pd.DataFrame(reliability)
    o.to_csv(D / "level_auc.csv", index=False)
    z.to_csv(D / "level_repeat.csv", index=False)
    print(
        o.query("score in ['post','floor','shortmin'] and match!='path'")
        .pivot(
            index=["panel", "target", "match", "n", "pos", "paired_fam"],
            columns="score",
            values="auc",
        )
        .round(3)
    )
    print(
        z[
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
