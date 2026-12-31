"""CPU replay with archived 8B token IDs, never resampling. No tuning on Y discrimination."""

import json, gzip, hashlib, glob
from pathlib import Path
import pandas as pd
from test_execution import tok, proto, grounding_span
from fw_layout import layout
from types import SimpleNamespace
from path_credit import evidence_trace


def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


tok.decode = lambda ids, skip_special_tokens=True: tok.raw.decode(
    ids, skip_special_tokens=skip_special_tokens
)
src = Path("../../../method/visual_trace_20261231_v1")


def read(*, with_state=False):
    data = []
    seen = set()
    for f in sorted(glob.glob("private/visual_trace*/jobs*.jsonl")):
        for r in map(json.loads, open(f)):
            uid = r["uid"]
            rep = r["rep"]
            n = r["crops"]
            assert (uid, rep) not in seen
            seen.add((uid, rep))
            p = (
                Path("private/trace8b_g8_check_20261230_v1")
                / r["panel"]
                / "traces"
                / (digest(uid) + ".gz")
            )
            tr = json.load(gzip.open(p))[rep]
            seg = tr["segments"]
            ids = r["ids"] + seg[-1][0]
            assert digest(ids) == tr["snapshot"]["ids_hash"] and tr["Y"] == r["Y"]
            spans = []
            off = 0
            for act, flag in seg[: 2 * n]:
                if flag:
                    parsed = proto.parse_step(tok.decode(act).strip())
                    spans.append(
                        grounding_span(tok.convert_ids_to_tokens(act), parsed, off)
                    )
                off += len(act)
            s = dict(
                grid=r["grid"],
                images=r["views"],
                segments=seg,
                ids=ids,
                initial_length=r["ends"][0],
                env=SimpleNamespace(boxes=tr["boxes"]),
                g0_spans=spans,
            )
            if n:
                cuts, masks = layout(s, tok, proto)
                assert cuts == r["ends"]
            else:
                masks = []
            extra = {}
            if with_state:
                s.update(cap=32768, terminal=r["end"])
                extra = dict(state=s, options=r["options"], target=r["target"])
            data.append(
                dict(
                    **extra,
                    uid=uid,
                    rep=rep,
                    n=n,
                    Y=r["Y"],
                    L=sum(len(x) for x, b in seg if b),
                    lens=[len(m["ids"]) for m in masks],
                )
            )
    assert len(data) == 592
    return data


def main():
    vals = pd.read_csv(src / "turns.csv", float_precision="round_trip")
    raw = pd.DataFrame(read())
    raw["sd"] = raw.groupby("uid").Y.transform("std")
    raw["a"] = (raw.Y - raw.groupby("uid").Y.transform("mean")) / (raw.sd + 1e-6)
    cases = []
    matched = 0
    hits = 0
    for z in raw.itertuples():
        if not z.n:
            continue
        g = vals[(vals.uid == z.uid) & (vals.rep == z.rep)].sort_values("t")
        assert len(g) == z.n
        v, c = evidence_trace([g.iloc[0].p0, *g.p], list(g.pm))
        assert max(abs(g.G3 - c)) < 1e-10 and max(abs(g.G - v)) < 1e-10
        # Timing/coverage control only. Same Mask scores, no low-resolution inputs.
        for j in range(1, z.n):
            a0, a1, a2 = g.iloc[j - 1].p0, g.iloc[j - 1].p, g.iloc[j].p
            if (
                abs(a1 - a0) <= 0.06209738914294238
                and a2 > max(a0, a1) + 0.06209738914294238
            ):
                hits += int(z.a != 0 and v[j] > 0)
                matched += (
                    abs(z.a)
                    * 0.3
                    * min(1, v[j] / 0.07)
                    * (0.25 * z.lens[j - 1] + 0.75 * z.lens[j])
                    / z.L
                )
                break
        for t, l in enumerate(z.lens):
            cases.append(
                dict(
                    uid=z.uid,
                    rep=z.rep,
                    t=t + 1,
                    Y=z.Y,
                    n=z.n,
                    L=z.L,
                    l=l,
                    a=z.a,
                    v=v[t],
                    c=c[t],
                )
            )
    print("same-panel old gate mask hits, seq_L1", hits, matched / len(raw))
    df = pd.DataFrame(cases)
    a = df[df.a != 0].copy()
    print(
        "total/mixed trajectories, mixed nonzero crops paths",
        len(raw),
        sum(raw.sd > 0),
        len(a.groupby(["uid", "rep"])),
    )
    print(
        "actions/all mixed pos, field tokens",
        len(df),
        len(a),
        sum(a.c > 0),
        a.l.sum(),
        a[a.c > 0].l.sum(),
    )
    print("c among positives", a[a.c > 0].c.quantile([0.25, 0.5, 0.75, 0.95]))
    print("logical ordinary, mask", len(a) + len(a.groupby(["uid", "rep"])), len(a))
    out = []
    for tau in [0.07, 0.10, 0.14]:
        for kappa in [0.05, 0.10, 0.15, 0.20, 0.30]:
            r = kappa * (a.c / tau).clip(upper=1)
            out.append(
                dict(
                    tau=tau,
                    kappa=kappa,
                    sat=(a.c >= tau).sum() / sum(a.c > 0),
                    field_mean=(r * a.l).sum() / a.l.sum(),
                    hit_mean=(r * a.l).sum() / a[a.c > 0].l.sum(),
                    seq_relative=(r * a.l / a.L).sum() / sum(raw.sd > 0),
                    seq_L1=(r * a.l * a.a.abs() / a.L).sum() / len(raw),
                    max_fraction=r.max(),
                )
            )
    print(pd.DataFrame(out).round(5).to_string(index=False))
    pd.DataFrame(out).to_csv("doses.csv", index=False)
    d = Path("private/formal_v1_grpo/rd8b_b0_51_20261229_v1")
    cost = list(map(json.loads, open(d / "cost_steps.jsonl")))
    steps = list(map(json.loads, open(d / "stage_gate.jsonl")))
    print(
        "old",
        len(cost),
        sum(x["h_seq_l1"] for x in cost) / sum(8 * x["groups"] for x in cost),
    )
    print(
        "old avg time/old gold/total",
        sum(x["timing"]["step"] for x in steps) / len(steps),
        sum(x["estimated_gold_critical_s"] for x in steps) / len(steps),
        sum(x["timing"]["step"] for x in steps) / 3600,
    )
    print("old eligible", sum(x["eligible"] for x in cost) / len(cost))


if __name__ == "__main__":
    main()
