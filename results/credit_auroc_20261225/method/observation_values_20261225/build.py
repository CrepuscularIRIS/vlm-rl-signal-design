"""Reconcile archived B16 traces, frozen readouts, independent draws and free continuations."""

from pathlib import Path
import gzip, json, hashlib, re
import numpy as np
import pandas as pd
from tokenizers import Tokenizer

D = Path(__file__).resolve().parent
C = D.parents[1] / "ideaspark_run/condition-continue-credit"
F = D.parent / "gold_echo_20261224"
keys = ["uid", "rep", "k"]


def csv(f):
    return pd.read_csv(f, float_precision="round_trip")


def read(f):
    return json.loads(f.read_bytes())


def build():
    tk = Tokenizer.from_file(
        "DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json"
    )
    plan = {x["id"]: x for x in read(C / "signal_search_within_20261210/design.json")}
    obs = {}
    for old, sd in enumerate(
        ["signal_search_within_20261210", "signal_search_rank_20261210"]
    ):
        for f in sorted((C / sd / "expanded").glob("*.json")):
            doc = read(f)
            for r in doc["items"]:
                if r["id"] not in plan:
                    continue
                assert plan[r["id"]]["prior_receipt"] == bool(old)
                key = r["uid"], r["rep"], r["k"]
                assert key not in obs
                obs[key] = doc["sha"], r["trace_sha"], r["answers"]
    assert len(obs) == 948
    base = csv(D.parent / "action_likelihood_20261221/retest/F4.csv")
    ev = {
        (e["uid"], e["rep"], e["k"]): e
        for e in read(C / "gold_path_hypothesis_20261212/events.json")
    }
    frame = csv(D.parent / "gold_location_20261224/frame.csv").query("sample==True")
    out = []
    for file in sorted((C / "gold_condition_20261212/data/rows").glob("*.json")):
        q = read(file)
        u = q["uid"]
        gold = q["gold"]
        op = q["options"]
        mc = bool(op)
        f = C / "soft_anchor_s2_independent_20261208/traces" / q["file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == q["trace_sha"]
        tr = {t["rep"]: t for t in json.load(gzip.open(f))}
        enc = tk.encode("<answer>" + gold + "</answer>", add_special_tokens=False)
        assert q["tail"] == enc.ids
        body = [
            i for i, (l, h) in enumerate(enc.offsets) if l < 8 + len(gold) and h > 8
        ]
        assert body
        orig = set(base[base.uid == u].rep.tolist())
        for rep in sorted(orig | set(frame[frame.uid == u].rep.tolist())):
            t = tr[rep]
            T = len(t["snapshot"]["boxes"]) - 1
            st = {r["k"]: r for r in q["records"] if r["rep"] == rep}
            assert sorted(st) == list(range(T + 1)) and 2 <= T <= 5
            seeds = set()
            P = []
            G = []
            for k in range(T + 1):
                r = st[k]
                assert t["Y"] == r["Y"]
                if mc:
                    v = np.array(r["opt"], float)
                    p = np.exp(v - v.max())
                    p /= p.sum()
                    P.append(p)
                    G.append(p[op.index(gold)])
                else:
                    G.append(np.exp(np.mean(np.array(r["per_token"])[body])))
            mass = 0
            for k in range(1, T + 1):
                key = (u, rep, k)
                e = ev.get(key)
                if rep in orig:
                    assert (
                        hashlib.sha256(
                            json.dumps(
                                [
                                    u,
                                    t["segments"][: 2 * k - 2],
                                    t["snapshot"]["boxes"][1:k],
                                ]
                            ).encode()
                        ).hexdigest()
                        == e["state"]
                    )
                a, b = G[k - 1 : k + 1]
                nxt = G[min(k + 1, T)]
                lo = min(G[k:])
                d = dict(
                    uid=u,
                    rep=rep,
                    k=k,
                    sha=q["sha"],
                    panel=int(rep in orig),
                    bench=q["source"],
                    y=t["Y"],
                    mc=int(mc),
                    length=T,
                    left=T - k,
                    pre=a,
                    post=b,
                    dp=b - a,
                    A=max(0, b - a),
                    R=max(0, lo - a),
                    R1=max(0, min(b, nxt) - a),
                    cap=max(0, min(b, G[-1]) - a),
                    end=G[-1] - a,
                    late=k - T,
                    log=np.log(b) - np.log(a),
                    nextA=max(0, nxt - b),
                    nextR=max(0, min(G[k + 1 :]) - b) if k < T else 0,
                    U=4 * b * (1 - b),
                    echo=4 * b * (1 - b) * max(0, nxt - b),
                    net2=nxt - a,
                    first=G[0],
                )
                mass += d["R"]
                if mc:
                    h = op.index(gold)
                    x = P[k - 1].copy()
                    z = P[k].copy()
                    x[h] = z[h] = -1
                    w = x.argmax()
                    d.update(
                        odds=d["log"] + np.log1p(-a) - np.log1p(-b),
                        C=max(0, x.max() - a) - max(0, z.max() - b),
                        E=x[w] - z[w],
                        oldwrong=op[w],
                        tie=int(sum(x == x.max()) > 1),
                        wrongtop=int(x.max() > a),
                    )
                if k > 1 and rep in orig:
                    sha, ts, answers = obs.pop(key)
                    assert sha == q["sha"] and ts == q["trace_sha"]
                    for side, name in [("pre", "before"), ("post", "after")]:
                        z = answers[side]
                        assert len(z) == 4
                        for r in z:
                            assert r["seed"] not in seeds
                            seeds.add(r["seed"])
                        d[name] = sum(r["Y"] for r in z)
                        assert d[name] == e[name]
                        d[name + "1"] = sum(r["Y"] for r in z[:2])
                        d[name + "2"] = d[name] - d[name + "1"]
                        d[name + "Valid"] = sum(bool(r["valid"]) for r in z)
                        if mc:
                            ans = [
                                re.findall(r"<answer>(.*?)</answer>", r["text"], re.S)
                                for r in z
                            ]
                            v = [
                                s[-1].strip() if s and r["valid"] else ""
                                for s, r in zip(ans, z)
                            ]
                            d[name + "Parsed"] = int(
                                all(s in op for s in v) and v.count(gold) == d[name]
                            )
                            d[name + "Err"] = v.count(op[w])
                out.append(d)
            assert abs(mass - (G[-1] - min(G))) < 1e-10
    assert not obs
    x = pd.DataFrame(out).sort_values(keys).reset_index(drop=True)
    x.to_csv(D / "all_scores.csv", index=False)
    x = x[x.panel == 1].copy()
    assert len(x) == 1248 and not x.duplicated(keys).any()
    test = x.query("k>1").merge(base, on=keys, validate="1:1", suffixes=("", "_ref"))
    for col in [
        "pre",
        "post",
        "dp",
        "odds",
        "before",
        "after",
        "sha",
        "bench",
        "y",
        "mc",
    ]:
        assert (
            (test[col] == test[col + "_ref"]).all()
            if col in ["sha", "bench"]
            else np.allclose(test[col], test[col + "_ref"], equal_nan=True)
        )
    x = x.merge(
        base[keys + ["gray", "detail", "p_resid"]], on=keys, how="left", validate="1:1"
    )
    assert (x.R <= x.A).all() and (x.R <= x.R1).all() and (x.R <= x.cap).all()
    assert (x.query("left==0").R == x.query("left==0").A).all()
    x["path"] = x.uid + "_" + x.rep.astype(str)
    for path, g in x.groupby("path"):
        for i, r in g[g.k >= 2].iterrows():
            tail = g[g.k >= r.k]

            def put(key, val):
                x.loc[i, key] = int(val)

            for s in ["", "1", "2"]:
                pre = r["before" + s]
                after = tail["after" + s].values
                put("instant" + s, after[0] > pre)
                put("keep" + s, min(after) > pre)
                put("finish" + s, after[-1] > pre)
            put("robust", r.before < 3 and tail.after.min() >= 3)
            put("recover", r.before <= 1 and r.after >= 3)
            put("valid", r.beforeValid == 4 and tail.afterValid.min() == 4)
            put("eliminate", r.beforeErr > r.afterErr)
            put("clear", r.beforeErr > 0 and r.afterErr == 0)
            put("lastCount", tail.after.iloc[-1])
            put("lowCount", tail.after.min())
            if r.left >= 1:
                put("nextup", tail.after.iloc[1] > r.before)
                put("fwd", tail.after.iloc[1:].min() > r.before)
            if r.left >= 2:
                put("held", tail.after.iloc[2] > r.before)
                if r.k >= 3:
                    # State k-1,k,k+1. Post of each vs pre of following action.
                    for j, c in enumerate(
                        [g.set_index("k").after, g.set_index("k").before.shift(-1)]
                    ):
                        a, b, h = c.loc[r.k - 1 : r.k + 1].values
                        assert np.isfinite([a, b, h]).all()
                        put("repI" + str(j), b > a)
                        put("repR" + str(j), min(b, h) > a)
    print(
        x.groupby(["bench", "mc"]).agg(
            n=("k", "size"), paths=("path", "nunique"), fam=("sha", "nunique")
        )
    )
    print("valid draws", x.beforeValid.sum() + x.afterValid.sum())
    x.to_csv(D / "states.csv", index=False)
    return x


if __name__ == "__main__":
    build()
