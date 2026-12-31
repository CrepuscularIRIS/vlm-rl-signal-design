"""CPU tests. No model downloads, no GPU work, no generation."""

import json, math, sys
from collections import Counter
from types import SimpleNamespace as NS
import pytest, torch
import calibrate as cal
from path_credit import evidence_trace, apply_trace
from trace_reader import queries, replay, answer_logp
from fw_rollout import plan


def test_evidence():
    v, c = evidence_trace([0.1, 0.2, 0.7, 0.9, 0.4], [0.3, 0.3, 0.8, 0.2])
    assert v == pytest.approx([0, 0.4, 0.1, 0])
    assert c == pytest.approx(
        [(0.8 * 0.4 + 0.64 * 0.1) / 2.44, (0.4 + 0.08) / 2.44, 0.1 / 1.8, 0]
    )
    assert evidence_trace([0.2, 0.3], [0.1], k=1)[1] == pytest.approx([0.1])
    assert evidence_trace([0.2], []) == ([], [])
    for m in [float("nan"), 1.01, -1]:
        with pytest.raises(ValueError):
            evidence_trace([0.1, 0.3], [m])
    with pytest.raises(ValueError):
        evidence_trace([0.1, 0.2], [])
    with pytest.raises(OverflowError):
        queries(tokenizer(), {"group": "G4", "ground_truth": "cat"}, [50], 51)


def tokenizer():
    cal.tok.encode = lambda text, add_special_tokens=False: (
        cal.tok.raw.encode(text, add_special_tokens=add_special_tokens).ids
    )
    return cal.tok


def test_open():
    tok = tokenizer()
    target = {"group": "G4", "ground_truth": "hello world"}
    pre, body, label = queries(tok, target, [10], 2048)[0]
    assert label is None and len(body) > 1 and pre[-len(body) + 1 :] == body[:-1]
    h = torch.arange(20, dtype=torch.float).view(1, 4, 5)
    assert answer_logp(lambda x: x, h, [0, 2], None).item() == pytest.approx(
        torch.log_softmax(h[0, -1], -1)[[0, 2]].mean().item()
    )


def test_cache(monkeypatch):
    # A causal running sum makes stale suffixes and position changes detectable.
    monkeypatch.setitem(
        sys.modules,
        "caption_contracts",
        NS(
            grid_list=lambda g: g,
            positions_for_sequence=lambda p, ids, g, d: torch.arange(len(ids)).repeat(
                d, 1
            ),
        ),
    )

    class KV:
        def __init__(self, x):
            self.x = x

        def get_seq_length(self):
            return self.x.shape[1]

        def crop(self, n):
            self.x = self.x[:, :n]

    def forward(
        input_ids, position_ids, past_key_values=None, attention_mask=None, **kw
    ):
        x = (input_ids + position_ids[1]).float()
        if attention_mask is not None:
            x = x * attention_mask
        if past_key_values is None:
            kv = KV(x)
        else:
            kv = past_key_values
            kv.x = torch.cat((kv.x, x), 1)
        return NS(
            past_key_values=kv, last_hidden_state=kv.x.cumsum(1)[:, -x.size(1) :, None]
        )

    forward.language_model = forward

    def head(h):
        return torch.cat([h / 100, torch.zeros_like(h)], -1)

    model = NS(
        training=False,
        model=forward,
        config=NS(vision_start_token_id=10, vision_end_token_id=12),
        parameters=lambda: iter([torch.zeros(1)]),
        lm_head=head,
    )
    proc = NS(image_token_id=11)
    ids = [1, 10, 11, 12, 3] * 3
    grid = [[1, 2, 2]] * 3
    cache = lambda images: {"image_grid_thw": torch.tensor(grid[: len(images)])}
    stats = Counter()
    qs = [([2, 3], [0, 1], 1)] * 3
    calls = lambda ini: replay(
        model, proc, ids, [5, 10, 15], [1] * 3, grid, qs, cache, stats, initial=ini
    )
    out = calls(None)
    assert (
        stats["prefills"] == 1 and stats["real_reads"] == 3 and stats["mask_reads"] == 2
    )
    assert out == calls(out["real"][0]) and stats["real_reads"] == 5
    for i in (1, 2):
        n = 5 * (i + 1)
        ref = replay(
            model,
            proc,
            ids[:n],
            [n],
            [1] * (i + 1),
            grid[: i + 1],
            qs[:1],
            cache,
            stats,
            first_depth=i,
            validate=True,
        )
        assert out["real"][i] == ref["real"][0]
        assert out["mask"][i] == ref["dense"][0] != out["real"][i]


def exclude(terminal, last, trunc, over):
    return terminal in ("length", "context_limit", "no_answer") or last


def test_replay(tmp_path, monkeypatch):
    if not cal.Path("private").exists():
        pytest.skip("archived G8 fixtures not installed")
    import success_cost, path_credit
    import pandas as pd

    torch.set_num_threads(2)
    vals = pd.read_csv(cal.src / "turns.csv", float_precision="round_trip")
    turns = {
        (q, int(i)): g.sort_values("t") for (q, i), g in vals.groupby(["uid", "rep"])
    }
    data = sorted(cal.read(with_state=True), key=lambda z: (z["uid"], z["rep"]))
    tok = tokenizer()
    monkeypatch.setenv("SHADOW_EVIDENCE", str(tmp_path))
    for k, v in dict(
        CAPTION_SUCCESS_COST=0,
        CAPTION_SUCCESS_COST_ALPHA=0,
        CAPTION_SUCCESS_COST_GATE="raw_all_correct",
        CAPTION_MASK_OVERTURN=1,
        CAPTION_MASK_TRUNCATED=1,
        CAPTION_EXCLUDE_GROUP_STATS=1,
        FW_VARIANT="evidence_trace",
        FW_PLACEMENT="joint",
        FW_HORIZON=3,
        FW_DISCOUNT=0.8,
        FW_TAU_V=0.07,
        FW_STRENGTH=0.10,
    ).items():
        monkeypatch.setenv(k, str(v))
    path_credit.settings()
    # GPU-only parity runs separately before dispatch.
    monkeypatch.setattr(path_credit, "credit", apply_trace)
    totals = Counter()
    for off in range(0, len(data), 8):
        g = data[off : off + 8]
        q = g[0]["uid"]
        assert {r["uid"] for r in g} == {q}
        states = [r["state"] for r in g]
        opts = g[0]["options"]
        target = dict(
            group="G2",
            ground_truth=opts[g[0]["target"]],
            question="\n".join(k + ". choice" for k in opts),
        )
        meta = [
            dict(env=dict(qid=q, joint_target=target), images=[s["images"][0]])
            for s in states
        ]
        by_ids = {
            tuple(
                s["ids"][
                    : s["initial_length"] + sum(len(x) for x, a in s["segments"][:-1])
                ]
            ): i
            for i, s in enumerate(states)
        }

        def score(ids, cuts, images, grid, probes, initial):
            i = by_ids[tuple(ids)]
            t = turns[q, i]
            xs = [t.iloc[0].p0, *t.p]
            if initial is not None:
                assert math.exp(initial) == pytest.approx(xs[0])
            totals["prefills"] += 1
            totals["reads"] += 2 * len(t) + int(initial is None)
            return dict(real=list(map(math.log, xs)), mask=[None, *map(math.log, t.pm)])

        rows = plan(states, meta, tok, cal.proto, exclude, score)
        assert [r["Y"] for r in rows] == [r["Y"] for r in g]
        scores = torch.tensor([r["Y"] for r in g], dtype=torch.float32)
        stock = (scores - scores.mean()) / (scores.std() + 1e-6)
        masks = []
        ids = []
        for i, (r, s, m, j) in enumerate(zip(g, states, meta, rows, strict=True)):
            m.update(
                joint=j,
                caption_qid=q,
                caption_recipe=dict(boxes=s["env"].boxes[1:]),
                caption_grid=s["grid"],
                caption_excluded=False,
                caption_last_round_grounding=False,
                caption_terminal=s["terminal"],
                caption_gen_tokens=r["L"],
                excluded_last_ids=[],
            )
            masks.append(
                torch.tensor([int(a) for seg, a in s["segments"] for x in seg])
            )
            ids.append(torch.tensor([x for seg, a in s["segments"] for x in seg]))

        def pad(x):
            return torch.nn.utils.rnn.pad_sequence(x, batch_first=True)

        mask = pad(masks)
        adv = stock[:, None] * mask
        expected = adv.clone()
        for i, j in enumerate(rows):
            if not stock[i] or not g[i]["n"]:
                continue
            assert j["status"] == "ready", (q, i, j["status"])
            for w, c in zip(j["masks"], turns[q, i].G3, strict=True):
                idx = sorted(w["caption"] + w["box"] + w["source"])
                expected[i, idx] = float(stock[i]) + 0.1 * abs(float(stock[i])) * min(
                    1, c / 0.07
                )
        dt = NS(
            batch=dict(response_mask=mask, advantages=adv, responses=pad(ids)),
            non_tensor_batch={"uid": [q] * 8},
        )
        success_cost.apply(dt, meta, scores.tolist(), off // 8 + 1)
        assert torch.equal(dt.batch["returns"], expected)
        assert torch.equal(adv, expected)
        assert torch.equal(adv.sign(), (stock[:, None] * mask).sign())
    records = list(
        map(json.loads, (tmp_path / "cost_steps.jsonl").read_text().splitlines())
    )
    for r in records:
        for k in [
            "requested",
            "real_requested",
            "mask_requested",
            "h_tokens",
            "echo_only",
            "h_rows",
            "h_seq_l1",
        ]:
            totals[k] += r[k]
    assert totals["h_tokens"] == 66245 and totals["mask_requested"] == 1527
    print("CPU token replay", dict(totals))


@pytest.mark.parametrize(
    "terminal,last", [("no_answer", False), ("length", False), ("answer", True)]
)
def test_excluded_group(terminal, last):
    tok = tokenizer()
    s = dict(
        segments=[(tok.encode("<answer>A</answer>"), True)],
        images=[1, 2],
        terminal="answer",
    )
    states = [s] * 7 + [
        dict(
            s,
            terminal=terminal,
            last_round_grounding=last,
            segments=[(tok.encode("<answer>B</answer>"), True)],
        )
    ]
    mm = dict(
        env=dict(qid="q", joint_target=dict(group="G2", ground_truth="A")), images=["q"]
    )
    rows = plan(states, [mm] * 8, tok, cal.proto, exclude, None)
    assert rows[-1]["excluded"] and all(r["status"] == "baseline" for r in rows)


def test_duplicate_and_one_crop(monkeypatch):
    import fw_rollout

    tok = tokenizer()
    root = dict(
        images=[1, 2],
        terminal="answer",
        env=NS(boxes=[[1], [2]]),
        ids=[1, 2, 3],
        grid=[[1], [2]],
        initial_length=1,
        cap=1000,
    )
    states = [
        dict(root, segments=[(tok.encode("<answer>" + a + "</answer>"), True)])
        for a in "AAAABBBB"
    ]
    meta = dict(
        env=dict(
            qid="q",
            joint_target=dict(
                group="G2", ground_truth="A", question="A. a\nB. b\nC. c\nD. d"
            ),
        ),
        images=["q"],
    )
    monkeypatch.setattr(fw_rollout, "layout", lambda *a: ([1, 3], [{}]))
    calls = []

    def score(*args):
        calls.append(args)
        return dict(real=[-2, -1], mask=[None, -3])

    rows = plan(states, [meta] * 8, tok, cal.proto, exclude, score)
    assert len(calls) == 1 and all(r["logical"] == 3 for r in rows)


def test_milestone(tmp_path, monkeypatch):
    from rolling_checkpoint import audit_step

    monkeypatch.setenv("SHADOW_EVIDENCE", str(tmp_path))
    (tmp_path / "cost_steps.jsonl").write_text(
        "".join(
            json.dumps(
                dict(
                    step=i,
                    variant="evidence_trace",
                    B0=False,
                    groups=256,
                    requested=6,
                    real_requested=4,
                    mask_requested=2,
                )
            )
            + "\n"
            for i in range(1, 9)
        )
    )
    audit_step(8, tmp_path)
    assert (
        json.loads((tmp_path / "milestone_reports/step08.json").read_text())["rows"]
        == 16384
    )


@pytest.mark.parametrize("step", [1, 51])
def test_stage_gate(tmp_path, monkeypatch, step):
    import stage_gate as gate
    from path_credit import UNITS
    import time

    root = tmp_path
    env = dict(
        CAPTION_SUCCESS_COST=0,
        CAPTION_SUCCESS_COST_ALPHA=0,
        CAPTION_MASK_OVERTURN=1,
        FW_VARIANT="evidence_trace",
        FW_PLACEMENT="joint",
        FW_HORIZON=3,
        FW_DISCOUNT=0.8,
        FW_TAU_V=0.07,
        FW_STRENGTH=0.10,
        SHADOW_EVIDENCE=root,
        CAPTION_VISION_CACHE_LOG_DIR=root,
        SHADOW_GATE_START_EPOCH=time.time(),
        CAPTION_UPDATE_LOG=root / "updates",
        SHADOW_PASS_ORDER=root,
        SC_RESUMED_STEP=0,
        SHADOW_GATE_STOP_STEP=51,
    )
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(gate, "__file__", str(root / "r/f/c/stage_gate.py"))

    def dump(name, obj, n=1):
        (root / name).write_text((json.dumps(obj) + "\n") * n)

    dump("step1_parity.json", dict(histories=29, max_abs_diff=0.01))
    order = list(map(str, range(12992)))
    (root / "pass1_uids.txt").write_text("\n".join(order))
    batch = order[(step - 1) * 256 : step * 256]
    groups = len(batch)
    dump("updates", dict(qids=batch, n_groups=groups, adv_nonzero_token_share=0.3))
    dump("stage_gate.jsonl", dict(timing={"step": 1800}), step - 1)
    cost = dict(
        method="evidence_trace",
        variant="evidence_trace",
        step=step,
        groups=groups,
        mixed_priced_success=0,
        mixed_priced_error=0,
        B0=False,
        active_groups=0,
        active_rows=0,
        priced_tokens=0,
        relative=True,
        horizon=3,
        discount=0.8,
        tau_v=0.07,
        strength=0.1,
        excluded=0,
        trunc=0,
        overturn=0,
        eligible=groups,
        h_tokens=2 * groups,
        gold_units=UNITS,
        requested=groups * 3,
        groups_by_kind={"G2": groups},
        real_requested=groups * 2,
        mask_requested=groups,
        coverage={"ready": groups},
        h_rows=groups,
        by_group={"mixed": {"caption_tokens": groups, "box_tokens": groups}},
        mass=1,
        intended_mass=1,
    )
    dump("cost_steps.jsonl", cost)
    for rank in range(4):
        dump(
            f"step{step:02d}_rank{rank}_actor.json",
            dict(
                lr=[0 if step == 1 else 1e-6],
                grad_norm=[0.5],
                optimizer_steps=groups // 32,
                visual_weights_changed=False,
                trainable_probe_max_delta=0 if step == 1 else 0.01,
            ),
        )
        dump(f"step{step:02d}_rank{rank}_old.json", dict(audit=dict(max_abs=0)))
        dump(
            f"gold_rank{rank}.jsonl",
            dict(
                rank=rank,
                backend="hf_sync_kv",
                reader="rollout",
                logical=48,
                requests=48,
                real_reads=32,
                mask_reads=16,
                saved=0,
                skipped=0,
                swapped=False,
                gold_units=UNITS,
                coverage={"ready": 16},
                prefills=16,
                elapsed_s=22,
            ),
            4 * (step - 1) + groups // 64,
        )
    trainer = NS(
        global_step=step,
        actor_rollout_ref_wg=NS(world_size=4),
        config=NS(worker=NS(actor=NS(global_batch_size=32))),
    )
    dump("cost_steps.jsonl", dict(cost, requested=0))
    with pytest.raises(AssertionError):
        gate.after_step(trainer, {"step": 1800})
    dump("cost_steps.jsonl", cost)
    gate.after_step(trainer, {"step": 1800})
    receipt = json.loads((root / "stage_gate.jsonl").read_text().splitlines()[-1])
    assert (
        receipt["stop"] == (step == 51)
        and receipt["gold_inputs"] == groups * 3
        and not receipt["early_stop"]
    )
