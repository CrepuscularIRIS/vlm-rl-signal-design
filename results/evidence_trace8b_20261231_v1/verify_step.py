from math import isclose
from pathlib import Path
import json, zipfile, sys

p = Path("@DATA_ROOT@/myproject")
tag = Path("package/RUN_TAG").read_text().strip()
arm = Path("arm").read_text().strip()
assert tag == "evidence_trace8b_20261231_v1"
e = p / "evidence/formal_v1_grpo" / tag
ck = p / "outputs" / ("grpo_fv1_" + tag) / "ckpt"
step = int(sys.argv[1])
assert step == 51
if step == 51:
    t = json.loads((ck / "checkpoint_tracker.json").read_text())
    assert t["last_global_step"] == step
    d = ck / f"global_step_{step}"
    a = json.loads((d / "RECOVERABLE.json").read_text())
    assert a["world"] == 4 and a["step"] == step and len(a["files"]) == 13
    for f, size in a["files"].items():
        assert (d / f).stat().st_size == size > 0 and zipfile.is_zipfile(d / f)
    assert (d / "dataloader.pt").is_file()
    for i in range(4):
        for k in ["model", "optim", "extra_state"]:
            assert f"actor/{k}_world_size_4_rank_{i}.pt" in a["files"]
rows = [json.loads(l) for l in (e / "stage_gate.jsonl").read_text().splitlines()]
assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
assert len(rows) == step
for r in rows[:step]:
    assert r["world"] == 4 and sorted(x["rank"] for x in r["actor"]) == list(range(4))
    for x in r["actor"]:
        assert (
            x["grad_finite"]
            and x["frozen_unchanged"]
            and x["optimizer_steps"] == (6 if r["step"] == 51 else 8)
        )
        assert x["lr"] == ([0.0] if r["step"] == 1 else [1e-6])
        assert (x["parameter_delta"] > 0) == (r["step"] > 1)
c = [json.loads(l) for l in (e / "cost_steps.jsonl").read_text().splitlines()]
assert len(c) == 51 and all(
    v["variant"] == arm
    and v["mixed_priced_success"] == v["mixed_priced_error"] == 0
    and v["horizon"] == 3
    and v["discount"] == 0.8
    and v["relative"]
    and not v["B0"]
    and not v["active_groups"]
    and v["tau_v"] == 0.07
    and v["strength"] == 0.10
    for v in c
)
assert not (e / "EARLY_STOP.json").exists()
order = (
    (p / "ideaspark_run/condition-continue-credit/preparation_20261130/pass1_uids.txt")
    .read_text()
    .splitlines()
)
ledger = [json.loads(l) for l in (e / "cost_rollouts.jsonl").read_text().splitlines()]
assert len(ledger) == 8 * 12992
for i in range(51):
    batch = ledger[i * 2048 : (i + 1) * 2048]
    from collections import Counter

    assert Counter(r["qid"] for r in batch) == Counter(
        {q: 8 for q in order[i * 256 : (i + 1) * 256]}
    )
    wins = Counter(r["qid"] for r in batch if r["Y"])
    assert c[i]["train_correct"] == sum(r["Y"] for r in batch)
    assert c[i]["requested"] == sum(1 + 2 * r["C"] for r in batch if "fw" in r)
    assert c[i]["h_rows"] == sum(
        any(r["fw"]["actual_delta"]) for r in batch if "fw" in r
    )
    mass = 0
    for r in batch:
        assert r["step"] == i + 1 and r["raw_all"] == int(wins[r["qid"]] == 8)
        assert r["gate"] == r["delta"] == 0
        assert bool(r["excluded"]) == bool(
            r["last_grounding"]
            or r["terminal"] in ("length", "context_limit", "no_answer")
        )
        assert r["policy_tokens"] == (0 if r["excluded"] else r["gen_tokens"])
        assert ("fw" in r) == (r["fw_status"] == "ready")
        if "fw" not in r:
            continue
        assert not r["excluded"] and r["stock"] and (2 * r["Y"] - 1) * r["stock"] > 0
        t = r["fw"]
        g = t["gold"]
        m = t["masked"]
        n = r["C"]
        assert (
            len(m) == len(g) - 1 == len(t["actual_delta"]) == n
            and not t["source_tokens"][0]
        )
        v = [max(0, min(g[j + 1] - g[j], g[j + 1] - m[j])) for j in range(n)]
        for j, x in enumerate(t["actual_delta"]):
            coeff = [1, 0.8, 0.64][: n - j]
            score = sum(a * b for a, b in zip(coeff, v[j : j + 3], strict=True)) / sum(
                coeff
            )
            assert isclose(t["trace"][j], score, abs_tol=1e-12) and isclose(
                t["value"][j], v[j], abs_tol=1e-12
            )
            assert 0 <= x and isclose(
                x, 0.10 * abs(r["stock"]) * min(1, score / 0.07), abs_tol=1e-6
            )
            assert (r["stock"] + x) * r["stock"] > 0
            assert t["lengths"][j] == sum(
                t[k + "_tokens"][j] for k in ["caption", "box", "source"]
            )
            mass += x * t["lengths"][j]
    assert isclose(mass, c[i]["mass"], abs_tol=1e-6)
print(
    json.dumps(
        dict(
            arm=arm,
            verified=step,
            tail_groups=c[-1]["groups"],
            rows=len(ledger),
            correct=sum(r["Y"] for r in ledger),
            overturn=sum(r["last_grounding"] for r in ledger),
            excluded=sum(r["excluded"] for r in ledger),
            mean_crops=sum(r["C"] for r in ledger) / len(ledger),
            process_tokens=sum(v["h_tokens"] for v in c),
            echo_only=sum(v["echo_only"] for v in c),
            seconds=sum(r["timing"]["step"] for r in rows),
        )
    )
)
