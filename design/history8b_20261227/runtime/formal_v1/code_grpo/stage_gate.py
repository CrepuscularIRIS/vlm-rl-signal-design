"""Stop only at complete runner boundaries, after actual nonzero update and real four-card timings."""

import json, os, time, math, subprocess, sys
from pathlib import Path


def after_step(trainer, timing):
    step = int(trainer.global_step)
    D = Path(os.environ["SHADOW_EVIDENCE"])
    cache = Path(os.environ["CAPTION_VISION_CACHE_LOG_DIR"])
    world = trainer.actor_rollout_ref_wg.world_size
    start = float(os.environ["SHADOW_GATE_START_EPOCH"])
    actors = [
        json.loads((cache / f"step{step:02d}_rank{i}_actor.json").read_text())
        for i in range(world)
    ]
    old = [
        json.loads((cache / f"step{step:02d}_rank{i}_old.json").read_text())
        for i in range(world)
    ]
    if os.environ.get("CAPTION_TREE_CREDIT") == "1":
        credit = json.loads((D / "live_credit.jsonl").read_text().splitlines()[-1])
    else:
        rec = json.loads(
            Path(os.environ["CAPTION_UPDATE_LOG"]).read_text().splitlines()[-1]
        )
        expected = (
            (Path(os.environ["SHADOW_PASS_ORDER"]) / "pass1_uids.txt")
            .read_text()
            .splitlines()[(step - 1) * 256 : step * 256]
        )
        assert set(expected) == set(rec["qids"]) and rec["n_groups"] == len(expected)
        cost = json.loads((D / "cost_steps.jsonl").read_text().splitlines()[-1])
        assert (
            cost["method"] == "pair_credit"
            and cost["step"] == step
            and cost["groups"] == len(expected)
        )
        credit = dict(
            step=step,
            funnel=dict(adv_nonzero_token_share=rec["adv_nonzero_token_share"]),
        )
    vals = [
        dict(
            rank=i,
            lr=x["lr"],
            grad_finite=all(math.isfinite(y) for y in x["grad_norm"]),
            optimizer_steps=x["optimizer_steps"],
            frozen_unchanged=not x["visual_weights_changed"],
            parameter_delta=x["trainable_probe_max_delta"],
            old_logprob_max_abs=old[i]["audit"]["max_abs"],
        )
        for i, x in enumerate(actors)
    ]
    assert all(
        v["grad_finite"] and v["frozen_unchanged"] and v["old_logprob_max_abs"] <= 1e-5
        for v in vals
    ), vals
    assert (
        credit["step"] == step
        and max(
            credit["funnel"].get("changed_tokens", 0),
            credit["funnel"].get("adv_nonzero_token_share", 0),
        )
        > 0
    )
    if step == 1:
        assert all(
            all(lr == 0 for lr in v["lr"]) and v["parameter_delta"] == 0 for v in vals
        ), vals
    else:
        assert all(any(lr > 0 for lr in v["lr"]) for v in vals), vals
        assert min(v["parameter_delta"] for v in vals) > 0, vals
    assert all(
        v["optimizer_steps"]
        == len(expected) // trainer.config.worker.actor.global_batch_size
        for v in vals
    )
    resumed = int(os.environ["SC_RESUMED_STEP"])
    stop = int(os.environ["SHADOW_GATE_STOP_STEP"])
    assert world == 4 and (resumed, stop) == (0, 51) and resumed < step <= stop
    if step == 1 and os.environ["FW_VARIANT"] != "standard":
        parity = json.loads(
            (Path(__file__).resolve().parents[3] / "step1_parity.json").read_text()
        )
        assert parity["max_abs_diff"] < 0.1 and parity["histories"] > 0, parity
    elapsed = time.time() - start
    path = D / "stage_gate.jsonl"
    prev = (
        [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    )
    seconds = [x["timing"]["step"] for x in prev] + [timing["step"]]
    normal = sum(seconds) / len(seconds)
    variant = os.environ["FW_VARIANT"]
    assert (
        cost["variant"] == variant
        and variant in ("immediate","full")
        and cost["mixed_priced_success"] == cost["mixed_priced_error"] == 0
    )
    assert cost["rho"] == float(os.environ["FW_RHO"]) and cost["strength"] == float(
        os.environ["FW_STRENGTH"]
    )
    assert len(prev) == step - 1 and os.getenv("CAPTION_SUCCESS_COST") == "0"
    assert cost["B0"] is False and cost["active_groups"] == cost["active_rows"] == cost["priced_tokens"] == 0
    assert os.getenv("CAPTION_MASK_OVERTURN") == "1" and cost["excluded"] == cost["trunc"] + cost["overturn"]
    reason = []
    if timing["step"] > 5400:
        reason.append("step_over_90min_8b")
    result = dict(
        step=step,
        world=world,
        timing=dict(timing),
        actor=vals,
        credit=credit["funnel"],
        elapsed_s=elapsed,
        normal_s=normal,
        stop=step >= stop,
        gf=cost,
        early_stop=reason,
    )
    if variant == "standard":
        assert (
            not list(D.glob("gold_rank*.jsonl"))
            and cost["requested"] == cost["h_tokens"] == 0
        )
    else:
        gold = []
        for rank in range(world):
            part = [
                json.loads(l)
                for l in (D / f"gold_rank{rank}.jsonl").read_text().splitlines()
            ]
            chunks = len(expected) // 64
            assert len(part) == 4 * (step - 1) + chunks
            gold.append(part[-chunks:])
        calls = sum(b["requests"] for p in gold for b in p)
        skipped = sum(b["skipped"] for p in gold for b in p)
        assert all(
            b["reader"] == "rollout"
            and not b["swapped"]
            and b["gold_units"] == cost["gold_units"]
            for p in gold
            for b in p
        )
        assert cost["requested"] == sum(b["logical"] for p in gold for b in p)
        assert sum(cost["groups_by_kind"].values()) == len(expected)
        assert (
            cost["rho"] == {"immediate":0., "full":.25}[variant]
            and cost["lowres"]
            and cost["relative"]
            and cost["tau_v"] == float(os.environ["FW_TAU_V"]) == 0.07
            and cost["strength"] == 0.3
            and cost["clipped_mass"] == 0
            and cost["actual_transfers"] <= cost["transfers"] <= cost["h_rows"]
        )
        assert cost["history_logical"] == sum(b["history_logical"] for p in gold for b in p)
        assert all(b["history_physical"]==b["history_logical"]+b["history_fallback"] for p in gold for b in p)
        if variant=="immediate":
            assert cost["history_logical"]==cost["transfers"]==0
        result.update(history_physical=sum(b["history_physical"] for p in gold for b in p),
                      history_critical_s=sum(max(b["history_seconds"] for b in block) for block in zip(*gold)))
        assert cost["h_rows"] == sum(b["ld_requests"] for p in gold for b in p)
        assert all(
            b["ld_physical"] == b["ld_requests"] + b["ld_fallback"]
            for p in gold
            for b in p
        )
        result.update(
            ld_physical=sum(b["ld_physical"] for p in gold for b in p),
            ld_estimated_critical_s=sum(
                max(b["ld_seconds"] for b in block) for block in zip(*gold)
            ),
        )
        fields = {
            f: sum(g.get(f + "_tokens", 0) for g in cost["by_group"].values())
            for f in ["caption", "source", "box"]
        }
        assert sum(fields.values()) == cost["h_tokens"] and (
            not cost["h_tokens"] or min(fields.values()) > 0
        )
        assert (
            abs(cost["mass"] + cost["clipped_mass"] - cost["intended_mass"])
            <= 4e-4 * cost["h_rows"]
        )
        if skipped > calls * 0.01:
            reason.append("gold_failure_gt_1pct")
        if (
            cost["coverage"].get("invalid_layout_or_answer", 0)
            > 0.01 * cost["eligible"]
        ):
            reason.append("layout_gt_1pct")
        result.update(
            gold_inputs=calls,
            gold_skipped=skipped,
            estimated_gold_critical_s=sum(
                max(b["elapsed_s"] for b in blocks) for blocks in zip(*gold)
            ),
        )
    if reason:
        result["stop"] = True
        (D / "EARLY_STOP.json").write_text(json.dumps(result, indent=2))
    with path.open("a") as f:
        f.write(json.dumps(result, allow_nan=False) + "\n")
    if step == 2:
        (D / "FIRST_TWO_STEP_ACCEPTANCE.json").write_text(
            json.dumps(dict(first=prev[0], second=result, variant=variant), indent=2)
        )
    print("[pair-gate]", json.dumps(result), flush=True)
    if result["stop"]:
        trainer._shadow_gate_stop = True
