"""Positive evidence on each crop, followed by a finite temporal backup."""

import json, math, os
from collections import Counter, defaultdict
from pathlib import Path
import torch

UNITS = {"G2": "option_probability", "G4": "geometric_mean_body_probability"}
FIELDS = ("caption", "box", "source")
K = 3
GAMMA = 0.8
TAU_V = 0.07
KAPPA = 0.10


def evidence_trace(gold, masked, *, k=K, gamma=GAMMA):
    if not (
        len(gold) == 1 + len(masked)
        and 0 <= len(masked) <= 5
        and isinstance(k, int)
        and k >= 1
        and 0 <= gamma <= 1
    ):
        raise ValueError("bad trace shape or horizon")
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (*gold, *masked)):
        raise ValueError("nonfinite or invalid probability")
    v = [
        max(0.0, g - max(m, b))
        for b, g, m in zip(gold[:-1], gold[1:], masked, strict=True)
    ]
    c = []
    for i in range(len(v)):
        xs = v[i : i + k]
        w = [gamma**j for j in range(len(xs))]
        c.append(math.fsum(p * x for p, x in zip(w, xs)) / math.fsum(w))
    return v, c


def settings():
    cfg = os.environ
    assert (
        cfg["CAPTION_SUCCESS_COST"] == "0"
        and float(cfg["CAPTION_SUCCESS_COST_ALPHA"]) == 0
    )
    assert cfg["FW_VARIANT"] == "evidence_trace" and cfg["FW_PLACEMENT"] == "joint"
    assert int(cfg["FW_HORIZON"]) == K and float(cfg["FW_DISCOUNT"]) == GAMMA
    assert float(cfg["FW_STRENGTH"]) == KAPPA and float(cfg["FW_TAU_V"]) == TAU_V
    assert 0 < KAPPA < 1 and TAU_V > 0


def credit(data, mm, rows):
    settings()
    check = json.loads(
        (Path(__file__).resolve().parents[3] / "step1_parity.json").read_text()
    )
    assert 0 <= check["max_abs_diff"] < 0.1 and check["histories"] == 29
    return apply_trace(data, mm, rows)


@torch.no_grad()
def apply_trace(data, mm, rows):
    adv = data.batch["advantages"]
    mask = data.batch["response_mask"].bool()
    ids = data.batch["responses"]
    assert adv.dtype == torch.float32 and adv.shape == mask.shape == ids.shape
    assert len(adv) == len(rows) == len(mm) and sorted(r["i"] for r in rows) == list(
        range(len(rows))
    )
    assert torch.isfinite(adv).all() and not adv[~mask].any()
    groups = defaultdict(list)
    stats = defaultdict(Counter)
    cov, kinds = Counter(), Counter()
    for r in rows:
        j = mm[r["i"]]["joint"]
        assert all(r[k] == j[k] for k in ("qid", "Y", "excluded"))
        assert not r["gate"] and not r["delta"]
        r.update(kind=j["kind"], fw_status=j["status"])
        groups[r["uid"]].append((r, j))
        cov[j["status"]] += 1
    for group in groups.values():
        assert len(group) == 8 and len({(r["qid"], j["kind"]) for r, j in group}) == 1
        kind = group[0][1]["kind"]
        assert kind in UNITS
        kinds[kind] += 1
        wins = sum(r["Y"] for r, j in group)
        valid = {r["Y"] for r, j in group if not r["excluded"]}
        name = {8: "all_correct", 0: "all_wrong"}.get(wins, "mixed")
        c = stats[name]
        c["groups"] += 1
        for r, j in group:
            assert r["raw_all"] == int(wins == 8)
            i, n, base = r["i"], r["C"], r["stock"]
            assert (adv[i, mask[i]] == base).all()
            if len(valid) != 2 or r["excluded"] or n == 0:
                assert j["status"] == "baseline" and not j["logical"]
                continue
            assert name == "mixed" and 1 <= n <= 5 and (2 * r["Y"] - 1) * base > 0
            c["eligible"] += 1
            if j["status"] != "ready":
                assert (
                    j["status"] in ("invalid_layout_or_answer", "context_limit")
                    and not j["logical"]
                )
                continue
            assert (
                n == len(j["masks"]) == len(j["masked"])
                and len(j["gold"]) == n + 1
                and j["logical"] == 2 * n + 1
            )
            for l, p in zip(
                j["log_gold"] + j["log_masked"], j["gold"] + j["masked"], strict=True
            ):
                assert (
                    math.isfinite(l)
                    and l <= 0
                    and math.isclose(math.exp(l), p, rel_tol=1e-12, abs_tol=1e-300)
                )
            v, trace = evidence_trace(j["gold"], j["masked"])
            weight = [min(1, x / TAU_V) for x in trace]
            spans = []
            prev = 0
            for k, w in enumerate(j["masks"]):
                ix = sorted(w["caption"] + w["box"] + w["source"])
                assert w["caption"] and w["box"] and bool(w["source"]) == (k > 0)
                assert (
                    len(ix) == len(set(ix))
                    and prev <= w["lo"] <= ix[0] <= ix[-1] < w["hi"] <= adv.shape[1]
                )
                assert (
                    mask[i, w["lo"] : w["hi"]].all() and ids[i, ix].tolist() == w["ids"]
                )
                spans.append(ix)
                prev = w["hi"]
            lengths = list(map(len, spans))
            inc = [KAPPA * abs(base) * x for x in weight]
            actual = [0.0] * n
            c["scored"] += 1
            c["actions"] += n
            c["saturated"] += sum(x >= TAU_V for x in trace)
            c["real"] += n + 1
            c["mask"] += n
            side = "success" if r["Y"] else "failure"
            for k, d in enumerate(inc):
                if not d:
                    continue
                assert d <= KAPPA * abs(base)
                val = adv.new_tensor(base + d).item()
                assert (
                    val * base > 0
                    and val >= base
                    and val - base <= KAPPA * abs(base) + 1e-6
                )
                if val == base:
                    c["rounded_requests"] += 1
                    continue
                adv[i, spans[k]] = val
                actual[k] = val - base
                c[side + "_changed_actions"] += 1
                c["echo_only"] += int(not v[k])
                c["changed_tokens"] += lengths[k]
                for field in FIELDS:
                    c[field + "_tokens"] += len(j["masks"][k][field])
            mass = math.fsum(l * d for l, d in zip(lengths, actual))
            target = math.fsum(l * d for l, d in zip(lengths, inc))
            assert abs(mass - target) < 4e-4
            c["mass"] += mass
            c["intended_mass"] += target
            c["seq_l1"] += mass / r["policy_tokens"]
            c["changed"] += int(mass > 0)
            c[side + "_mass"] += mass
            r["fw"] = dict(
                gold=j["gold"],
                masked=j["masked"],
                value=v,
                trace=trace,
                weight=weight,
                lengths=lengths,
                actual_delta=actual,
                **{f + "_tokens": [len(w[f]) for w in j["masks"]] for f in FIELDS},
            )
    m = stats["mixed"]
    assert not adv[~mask].any() and torch.isfinite(adv).all()
    return dict(
        method="evidence_trace",
        variant="evidence_trace",
        horizon=K,
        discount=GAMMA,
        strength=KAPPA,
        tau_v=TAU_V,
        relative=True,
        gold_units=UNITS,
        placement="joint",
        groups_by_kind=dict(kinds),
        requested=m["real"] + m["mask"],
        real_requested=m["real"],
        mask_requested=m["mask"],
        coverage=dict(cov),
        by_group=dict(stats),
        eligible=m["eligible"],
        h_rows=m["changed"],
        h_seq_l1=m["seq_l1"],
        h_tokens=m["changed_tokens"],
        mass=m["mass"],
        intended_mass=m["intended_mass"],
        echo_only=m["echo_only"],
    )
