"""Post-hoc loss, stability and delayed-donation checks."""

from measure import D, F, csv, keys, pd, auc, out, repeat, reliability


def extra():
    x = csv(D / "states.csv").query("k>=2 & mc==1 & left>0").copy()
    x["drop"] = x.A - x.R
    x["lost"] = 1 - x.keep
    m = csv(D / "states.csv")
    floor = m.iloc[::-1].groupby("path").post.cummin()
    x["floor"] = floor.loc[x.index]
    x["decline"] = x.post - x.floor
    x["enddrop"] = x.post - m.groupby("path").post.transform("last").loc[x.index]
    x["fall1"] = x.post - m.groupby("path").post.shift(-1).loc[x.index]
    x["countdrop"] = x.after > x.lowCount
    x["lostend"] = x.lastCount <= x.before
    x["unstable"] = x.lowCount < 3
    x["err"] = 1 - x.post
    x["prior"] = x.before
    x["gap"] = x.after - x.before
    x["small"] = -x.A
    x["block"] = x.left * 100 + x.before * 10 + x.after
    loss = ["decline", "enddrop", "fall1", "err", "small", "drop", "left", "prior"]
    for name, g in [
        ("gain", x[x.instant == 1]),
        ("both", x[(x.instant == 1) & (x.A > 0)]),
        ("confident", x[x.after >= 3]),
    ]:
        g = g.copy()
        if name == "both":
            g["ratio"] = g.R / g.A
            auc(name, g, "keep", ["A", "R", "ratio", "R1", "cap"])
        for t in (
            ["lost", "lostend", "countdrop"]
            if name != "confident"
            else ["unstable", "countdrop"]
        ):
            for j in [None, "block"]:
                auc(name, g, t, loss, j, ref="left")
    # Same post-state, independent F4 to qualify the current state.
    x["other"] = m.groupby("path").before.shift(-1).loc[x.index]
    h = x[(x.after >= 3) & (x.other >= 3)].copy()
    auc("confirmed", h, "unstable", loss, ref="left")
    # Only the immediately following step visible. Require current high F4, leave state t+2 unseen.
    q = x[(x.left >= 2) & (x.after >= 3)].copy()
    q["lost2"] = m.groupby("path").after.shift(-2).loc[q.index] < 3
    auc("high_held", q, "lost2", ["fall1", "err", "left", "small"], ref="err")
    # Independent state draws at both ends of the same transition wherever available.
    g = x[x.k >= 3].copy()
    g["same"] = g.after >= 3
    g["otherhigh"] = g.other >= 3
    g["othergain"] = g.other > m.groupby("path").after.shift().loc[g.index]
    repeat("interior", g, "same", "otherhigh")
    repeat("interior", g, "instant", "othergain")
    # Endpoints split in two, two independent F4 readings for all interior states.
    for path, v in x.groupby("path"):
        t = m[m.path == path].set_index("k")
        for i, r in v.iterrows():
            k = int(r.k)
            T = int(r.length)
            for j in [1, 2]:
                fr = (
                    [t.loc[2, "before" + str(j)] / 2]
                    + [
                        t.loc[l, "after"] / 4 if j == 1 else t.loc[l + 1, "before"] / 4
                        for l in range(2, T)
                    ]
                    + [t.loc[T, "after" + str(j)] / 2]
                )
                x.loc[i, "hybrid" + str(j)] = int(min(fr[k - 1 :]) > fr[k - 2])
    repeat("hybrid", x, "hybrid1", "hybrid2")
    z = csv(F / "cases.csv").merge(
        csv(D / "all_scores.csv"), on=keys + ["y"], validate="m:1"
    )
    for mode, r in z.query("k<4").groupby("mode"):
        r = r.copy()
        r["helps"] = r.free > 0
        r["hurts"] = r.free < 0
        for sub, g, t in [
            ("all", r, "helps"),
            ("success", r[r.y == 1], "hurts"),
            ("failure", r[r.y == 0], "helps"),
        ]:
            auc(mode + "_" + sub, g, t, ["nextA", "nextR", "echo", "net2"], ref="nextA")
    pd.DataFrame(out).to_csv(D / "extra_auc.csv", index=False)
    pd.DataFrame(reliability).to_csv(D / "extra_repeat.csv", index=False)
    print(
        pd.DataFrame(out)
        .query(
            "match=='any' and score in ['ratio','decline','left','fall1','err','nextR']"
        )[
            [
                "panel",
                "target",
                "score",
                "n",
                "pos",
                "paired_fam",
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
    extra()
