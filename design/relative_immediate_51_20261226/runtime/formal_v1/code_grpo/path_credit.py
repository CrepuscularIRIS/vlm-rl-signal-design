"""HD vs LD evidence on the earliest pair, including failure protection."""

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from lowres_credit import TAU as BANDS, allocate

UNITS = {"G2": "option_probability", "G4": "mean_token_logp"}
FIELDS = ("caption", "box", "source")
from equal_mass import immediate_delta, REFERENCE_RHO, KAPPA, TAU_V


def credit(data, mm, rows):
    cfg = os.environ
    check = json.loads(
        (Path(__file__).resolve().parents[3] / "step1_parity.json").read_text()
    )
    assert 0 <= check["max_abs_diff"] < 0.1 and check["histories"] == 29
    assert cfg["FW_VARIANT"] == "immediate" and float(cfg["FW_RHO"]) == 0.0
    assert (
        cfg["FW_PLACEMENT"] == "joint"
        and float(cfg["FW_STRENGTH"]) == KAPPA
        and float(cfg["FW_TAU_V"]) == TAU_V
    )
    assert cfg["CAPTION_SUCCESS_COST"] == "1"
    return apply_pairs(data, mm, rows, rho=float(cfg["FW_RHO"]))


@torch.no_grad()
def apply_pairs(data, mm, rows, *, rho):
    assert rho == 0.0
    adv = data.batch["advantages"]
    mask = data.batch["response_mask"].bool()
    ids = data.batch["responses"]
    assert adv.shape == mask.shape == ids.shape and len(rows) == len(mm) == len(adv)
    assert sorted(r["i"] for r in rows) == list(range(len(rows)))
    assert torch.isfinite(adv).all() and not adv[~mask].any()
    groups = defaultdict(list)
    stats = defaultdict(Counter)
    coverage, kinds = Counter(), Counter()
    logical_requests = 0
    for r in rows:
        j = mm[r["i"]]["joint"]
        assert all(j[k] == r[k] for k in ("qid", "Y", "excluded"))
        r.update(kind=j["kind"], fw_status=j["status"])
        coverage[j["status"]] += 1
        logical_requests += j["logical"]
        groups[r["uid"]].append((r, j))

    for group in groups.values():
        assert len(group) == 8 and len({(r["qid"], j["kind"]) for r, j in group}) == 1
        kind = group[0][1]["kind"]
        assert kind in UNITS
        kinds[kind] += 1
        wins = sum(r["Y"] for r, j in group)
        name = {8: "all_correct", 0: "all_wrong"}.get(wins, "mixed")
        c = stats[name]
        c["groups"] += 1
        for r, j in group:
            assert r["gate"] == r["raw_all"] == int(wins == 8)
            assert not r["delta"] or wins == 8
            eligible = name == "mixed" and not r["excluded"] and r["C"] >= 2
            if not eligible:
                assert j["status"] == "baseline" and not j["logical"]
                continue
            c["eligible"] += 1
            if j["status"] != "ready":
                assert j["status"] in ("invalid_layout_or_answer", "missing_gold")
                continue
            i, n = r["i"], r["C"]
            assert (
                n == len(j["masks"])
                and n + 1 == len(j["gold"]) == len(j["log_gold"]) == j["logical"]
            )
            assert all(
                math.isfinite(l)
                and l <= 0
                and math.isclose(math.exp(l), p, rel_tol=1e-12, abs_tol=1e-300)
                for l, p in zip(j["log_gold"], j["gold"])
            )
            assert (
                r["policy_tokens"] > 0
                and (2 * r["Y"] - 1) * r["stock"] >= 0
                and (adv[i, mask[i]] == r["stock"]).all()
            )
            prev, spans = 0, []
            for k, w in enumerate(j["masks"]):
                ix = sorted(w["caption"] + w["source"] + w["box"])
                assert w["caption"] and w["box"] and bool(w["source"]) == (k > 0)
                assert (
                    len(ix) == len(set(ix))
                    and prev <= w["lo"] <= ix[0] <= ix[-1] < w["hi"] <= adv.shape[1]
                )
                assert (
                    mask[i, w["lo"] : w["hi"]].all() and ids[i, ix].tolist() == w["ids"]
                )
                prev = w["hi"]
                spans.append(ix)
            lengths = list(map(len, spans))
            ld = j.get("lowres")
            hits, amounts = allocate(
                j["gold"], kind, lengths, rho, None if ld is None else ld["ld"]
            )
            t = r["fw"] = dict(
                gold=j["gold"],
                log_gold=j["log_gold"],
                lengths=lengths,
                lowres=ld,
                second_turns=[x + 1 for x in hits],
                actual_delta=[0.0] * n,
                **{f + "_tokens": [len(w[f]) for w in j["masks"]] for f in FIELDS},
            )
            if not hits:
                continue
            assert ld["second"] == hits[0] + 1
            total = sum(amounts)
            weight = min(1.0, total / TAU_V)
            factor = KAPPA * abs(r["stock"]) * weight
            increment = [0.0] * n
            later = hits[0]
            front_len, later_len = lengths[later-1:later+1]
            increment[later] = immediate_delta(r["stock"], weight, front_len, later_len)
            reference = factor * (front_len / 4 + 3 * later_len / 4)
            assert math.isclose(increment[later] * later_len, reference, abs_tol=1e-12)
            requested = math.fsum(d * l for d, l in zip(increment, lengths))
            t.update(weight=weight, requested_mass=requested, intended_delta=increment)
            c["saturated"] += int(total >= TAU_V)
            c["supported"] += int(factor > 0)
            c["zero_stock"] += int(total > 0 and not r["stock"])
            side = "success" if r["Y"] else "failure"
            t.update(value=total, actual_rho=rho if total else 0.0)
            c["selected"] += 1
            c["candidates"] += len(hits)
            c[side + "_selected"] += 1
            c["transfers"] += int(total > 0 and rho > 0)
            c["intended_mass"] += requested
            for k, d in enumerate(increment):
                if not d:
                    continue
                ix = spans[k]
                base = r["stock"]
                assert k == later and 0 < d and math.isfinite(d)
                assert math.isclose(d * len(ix), reference, abs_tol=1e-12)
                target = base + d
                assert target > 0 if r["Y"] else target < 0
                value = adv.new_tensor(target).item()
                actual = value - base
                assert actual >= 0 and (r["Y"] or value <= 0)
                assert abs(value - target) <= torch.finfo(adv.dtype).eps * max(
                    1.0, abs(target)
                )
                if actual == 0:
                    c["rounded_requests"] += int(target != base)
                    continue
                adv[i, ix] = value
                t["actual_delta"][k] = actual
                c[side + "_sum_relative"] += actual / abs(base)
                c[side + "_changed_actions"] += 1
                c["front_mass" if k == hits[0] - 1 else "later_mass"] += actual * len(
                    ix
                )
                assert value > 0 if r["Y"] else value < 0
                c["changed_tokens"] += len(ix)
                c["seq_l1"] += actual * len(ix) / r["policy_tokens"]
                for f in FIELDS:
                    count = len(j["masks"][k][f])
                    c[f + "_tokens"] += count
                    c[f + "_l1"] += actual * count
            mass = math.fsum(a * b for a, b in zip(t["actual_delta"], lengths))
            assert abs(mass - requested) < 4e-4
            c[side + "_changed"] += int(mass > 0)
            if mass:
                c[side + "_sum_response_ratio"] += (
                    mass / abs(r["stock"]) / r["policy_tokens"]
                )
            c[side + "_mass"] += mass
            c["actual_transfers"] += int(t["actual_delta"][hits[0] - 1] > 0)
            c["mass"] += mass
    m = stats["mixed"]
    assert not adv[~mask].any()
    return dict(
        method="pair_credit",
        variant="immediate",
        equal_mass=True,
        reference_rho=REFERENCE_RHO,
        rho=rho,
        strength=KAPPA,
        tau_v=TAU_V,
        relative=True,
        gold_units=UNITS,
        placement="joint",
        groups_by_kind=dict(kinds),
        requested=logical_requests,
        coverage=dict(coverage),
        by_group=dict(stats),
        eligible=m["eligible"],
        h_rows=m["selected"],
        h_seq_l1=m["seq_l1"],
        h_tokens=m["changed_tokens"],
        transfers=m["transfers"],
        actual_transfers=m["actual_transfers"],
        lowres=True,
        mass=m["mass"],
        intended_mass=m["intended_mass"],
        clipped_mass=m["clipped_mass"],
    )
