import sys, math, json
from pathlib import Path
from types import SimpleNamespace
import pytest, torch

sys.path.insert(0, str(Path(__file__).parent / "runtime/formal_v1/code_grpo"))
import path_credit as pc
import lowres_credit as lc
import success_cost as sc
import fw_rollout


@pytest.mark.parametrize(
    "p,hits",
    [
        ([0.2, 0.21, 0.8], [1]),
        ([0.2, 0.1, 0.9], []),
        ([0.3, 0.31, 0.35], []),
        ([0.6, 0.6, 0.6], []),
        ([0.10, 0.11, 0.3, 0.3, 0.9], [1, 3]),
        ([0.5, 0.47, 0.54], []),
        ([0.8, 0.1, 0.12, 0.7], [2]),
    ],
)
def test_gate(p, hits):
    lens = [11, 127, 65, 15][: len(p) - 1]
    for rho in [0.0, 0.25]:
        pick, mass = pc.allocate(p, "G2", lens, rho, 0.01 if hits else None)
        assert pick == hits
        v = p[hits[0] + 1] - p[hits[0]] if hits else 0
        assert sum(mass) == pytest.approx(v)
        if hits:
            j = hits[0]
            assert mass[j - 1] == pytest.approx(rho * v)
            assert mass[j] == pytest.approx((1 - rho) * v)


def test_g4():
    assert lc.candidates([0.005, 0.011, 0.025], "G4") == [1]
    assert lc.candidates([0.005, 0.011, 0.025], "G2") == []
    with pytest.raises(ValueError):
        lc.candidates([0.2, float("nan"), 0.9], "G4")


def fake(i, status):
    j = dict(qid="q", Y=int(i < 4), kind="G2", status=status, excluded=False, logical=0)
    if status == "ready":
        p = [0.2, 0.21, 0.9] if i != 1 else [0.2, 0.3, 0.4]
        if i != 1:
            j.update(lowres=dict(second=2, ld=0.4, hist_log=[[0., -6.]]))
        j.update(
            gold=p,
            log_gold=list(map(math.log, p)),
            logical=3,
            masks=[
                dict(lo=0, hi=4, caption=[1], box=[2], source=[], ids=[1, 2]),
                dict(
                    lo=6, hi=12, caption=[7, 8], box=[9], source=[10], ids=[7, 8, 9, 10]
                ),
            ],
        )
    return j


@pytest.mark.parametrize("rho", [0.0, 0.25])
def test_tokens(rho):
    idx = torch.arange(14).repeat(8, 1)
    mask = torch.ones_like(idx, dtype=torch.bool)
    mask[:, 4:6] = False
    initial = torch.where(mask, torch.tensor([1.0] * 4 + [-1.0] * 4)[:, None], 0.0)
    data = SimpleNamespace(
        batch=dict(advantages=initial.clone(), response_mask=mask, responses=idx)
    )
    mm = [
        {
            "joint": fake(
                i,
                "ready" if i in (0, 1, 4) else "baseline" if i == 3 else "missing_gold",
            )
        }
        for i in range(8)
    ]
    rows = [
        dict(
            uid="u",
            i=i,
            stock=float(initial[i, 0]),
            C=1 if i == 3 else 2,
            policy_tokens=12,
            gate=0,
            raw_all=0,
            delta=0,
            qid="q",
            Y=int(i < 4),
            excluded=False,
        )
        for i in range(8)
    ]
    if not rho:
        for item in mm: item["joint"].get("lowres",{}).pop("hist_log",None)
    report = pc.apply_pairs(data, mm, rows, rho=rho)
    assert report["requested"] == 9 == sum(x["joint"]["logical"] for x in mm)
    assert report["h_rows"] == 2 and report["mass"] == pytest.approx(
        2 * 0.30 * 4
    )
    diff = data.batch["advantages"] - initial
    expected = torch.zeros_like(diff)
    expected[[0, 4], 1:3] = rho * 0.6
    expected[[0, 4], 7:11] = (1 - rho) * 0.3
    torch.testing.assert_close(expected, diff)
    mm[0]["joint"]["masks"][1]["ids"][1] = 999
    data.batch["advantages"] = initial.clone()
    with pytest.raises(AssertionError):
        pc.apply_pairs(data, mm, rows, rho=rho)


@pytest.mark.parametrize("wins", [0, 4, 8])
def test_driver(wins, tmp_path, monkeypatch):
    for k, v in dict(
        CAPTION_SUCCESS_COST="0",
        CAPTION_SUCCESS_COST_GATE="raw_all_correct",
        CAPTION_SUCCESS_COST_ALPHA=str(sc.ALPHA),
        CAPTION_MASK_OVERTURN="1",
        CAPTION_MASK_TRUNCATED="1",
        CAPTION_EXCLUDE_GROUP_STATS="1",
        SHADOW_EVIDENCE=str(tmp_path),
    ).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("FW_VARIANT", "full")
    monkeypatch.setenv("FW_RHO", "0.25")
    monkeypatch.setenv("FW_PLACEMENT", "joint")
    monkeypatch.setenv("FW_STRENGTH", "0.30")
    monkeypatch.setenv("FW_TAU_V", "0.07")
    monkeypatch.setattr(
        pc, "__file__", str(tmp_path / "runtime/formal_v1/code_grpo/path_credit.py")
    )
    (tmp_path / "step1_parity.json").write_text('{"max_abs_diff":0.0,"histories":29}')
    scores = [int(i < wins) for i in range(8)]
    s = torch.tensor(scores, dtype=torch.float32)
    base = ((s - s.mean()) / (s.std() + 1e-6))[:, None].repeat(1, 14)
    data = SimpleNamespace(
        batch=dict(
            advantages=base.clone(),
            responses=torch.arange(14).repeat(8, 1),
            response_mask=torch.ones_like(base, dtype=torch.bool),
        ),
        non_tensor_batch={"uid": ["q"] * 8},
    )
    mm = []
    for i, y in enumerate(scores):
        n = 2 if i % 2 == 0 else 1
        j = fake(i, "ready" if wins == 4 and n == 2 else "baseline")
        j["Y"] = y
        mm.append(
            dict(
                caption_qid="q",
                caption_recipe=dict(boxes=[0] * n),
                caption_grid=[1] * (n + 1),
                caption_excluded=False,
                caption_terminal="answer" if y else "invalid",
                caption_last_round_grounding=False,
                caption_gen_tokens=14,
                excluded_last_ids=None,
                joint=j,
            )
        )
    sc.apply(data, mm, scores, 1)
    out = data.batch["advantages"]
    diff = out - base
    report = json.loads((tmp_path / "cost_steps.jsonl").read_text())
    assert report["mixed_priced_error"] == report["mixed_priced_success"] == 0
    assert report["B0"] is False and report["active_rows"] == report["priced_tokens"] == 0
    if wins in (0,8):
        assert torch.equal(base,out) and not out.any() and report["h_rows"] == 0
    if wins == 4:
        assert (
            report["variant"] == "full"
            and report["transfers"] == 4
            and report["rho"] == 0.25
        )
        assert diff[0, [1, 2]].sum().item() == pytest.approx(
            0.30 * base[0, 0].item(), abs=1e-6
        )
        assert diff[0, [7, 8, 9, 10]].sum().item() == pytest.approx(
            0.9 * base[0, 0].item(), abs=1e-6
        )
        assert (
            (out[4:] <= 0).all()
            and diff[4:].sum().item()
            == pytest.approx(2.4 * base[0, 0].item(), abs=1e-6)
            and report["h_rows"] == 4
            and report["mass"] == pytest.approx(4.8 * base[0, 0].item(), abs=1e-5)
        )
    if not wins:
        assert not out.any()


def test_read_filter(monkeypatch):
    import reward_caption

    flags = []
    monkeypatch.setattr(
        reward_caption, "compute_score", lambda x: [1, 1, 1, 1, 0, 0, 0, 0]
    )

    def layout(s, *args):
        flags.append(s["i"])
        return [1, 2, 3], [{}, {}]

    monkeypatch.setattr(fw_rollout, "layout", layout)
    monkeypatch.setattr(fw_rollout, "suffix", lambda *a: (None, [2], None))
    states = [
        dict(
            i=i,
            terminal="length" if i == 2 else "answer",
            segments=[([1], True)],
            images=[0, 1] if i == 1 else [0, 1, 2],
            ids=[1, 2, 3],
            grid=[[1]] * 3,
            cap=42,
            env=SimpleNamespace(boxes=[[0]] * 3),
        )
        for i in range(8)
    ]
    meta = [dict(env=dict(qid="q", joint_target=dict(group="G2")), images=[0])] * 8
    args = (
        states,
        meta,
        SimpleNamespace(decode=lambda *a, **kw: "ok"),
        None,
        lambda t, *a: t == "length",
    )
    rows, req = fw_rollout.plan(*args)
    assert (
        flags == [0, 3, 4, 5, 6, 7]
        and len(req) == 3
        and sum(r["logical"] for r in rows) == 18
    )
    monkeypatch.setattr(reward_caption, "compute_score", lambda x: [1] * 8)
    assert not fw_rollout.plan(*args)[1]
    monkeypatch.setattr(reward_caption, "compute_score", lambda x: [0] * 8)
    assert not fw_rollout.plan(*args)[1]


def test_lowres_only_later():
    from PIL import Image

    ims = [Image.effect_noise((48, 64), 100).convert("RGB") for _ in range(4)]
    source = [i.tobytes() for i in ims]
    req = [
        ([1, 2, k], [[1]] * (k + 1), ims[: k + 1], k, dict(group="G4"), 42)
        for k in range(4)
    ]
    rows = [dict(status="pending", indices=list(range(4)), kind="G4")]
    assert (
        fw_rollout.fill(
            rows, req, lambda b: [(x, math.log(x)) for x in [0.2, 0.2, 0.8, 0.9]]
        )
        == 0
    )

    def score(batch):
        assert len(batch) == 1
        ids, grid, img, k, target, cap = batch[0]
        assert k == 2 and len(img) == 3 and ids == [1, 2, 2] and len(grid) == 3
        assert (
            img[:2] == ims[:2]
            and img[2].size == ims[2].size
            and img[2].tobytes() != source[2]
        )
        return [(0.35, math.log(0.35))]

    assert lc.attach(rows, req, score) == 1 and rows[0]["lowres"] == dict(
        second=2, ld=0.35
    )
    assert [i.tobytes() for i in ims] == source
    assert (
        lc.allocate([0.2, 0.2, 0.8, 0.8, 0.99], "G4", [10] * 4, 0.25, 0.85)[1]
        == [0] * 4
    )


@pytest.mark.parametrize("stock", [-0.01, 0.0, -1.0])
def test_cap(stock):
    mm = [dict(joint=fake(i, "ready")) for i in range(8)]
    rows = [
        dict(
            uid="u",
            i=i,
            stock=1.0 if i < 4 else stock,
            C=2,
            policy_tokens=14,
            gate=0,
            raw_all=0,
            delta=0,
            qid="q",
            Y=int(i < 4),
            excluded=False,
        )
        for i in range(8)
    ]
    base = torch.tensor([r["stock"] for r in rows])[:, None].repeat(1, 14)
    for i, r in enumerate(rows):
        r["stock"] = base[i, 0].item()
    data = SimpleNamespace(
        batch=dict(
            advantages=base.clone(),
            response_mask=torch.ones_like(base),
            responses=torch.arange(14).repeat(8, 1),
        )
    )
    report = pc.apply_pairs(data, mm, rows, rho=0.25)
    assert (data.batch["advantages"][4:] <= 0).all()
    assert report["mass"] + report["clipped_mass"] == pytest.approx(
        report["intended_mass"]
    )
    torch.testing.assert_close(data.batch["advantages"][4:, 1:3], base[4:, 1:3] * 0.85)
    torch.testing.assert_close(
        data.batch["advantages"][4:, 7:11], base[4:, 7:11] * 0.775
    )


def test_missing_ld():
    with pytest.raises(ValueError):
        lc.allocate([0.1, 0.1, 0.8], "G2", [1, 2], 0.25, None)
    with pytest.raises(ValueError):
        lc.allocate([0.1, 0.1, 0.8], "G2", [1, 2], 0.25, float("nan"))


@pytest.mark.parametrize("v", [0.0, 0.007, 0.035, 0.07, 0.14])
def test_relative_strength(v):
    mm = [dict(joint=fake(i, "ready")) for i in range(8)]
    for m in mm:
        if "lowres" in m["joint"]:
            m["joint"]["lowres"]["ld"] = 0.9 - v
            if not v: m["joint"]["lowres"].pop("hist_log")
    a = torch.tensor([0.5] * 4 + [-1.5] * 4)[:, None].repeat(1, 14)
    rows = [
        dict(
            uid="u",
            i=i,
            stock=a[i, 0].item(),
            C=2,
            policy_tokens=14,
            gate=0,
            raw_all=0,
            delta=0,
            qid="q",
            Y=int(i < 4),
            excluded=False,
        )
        for i in range(8)
    ]
    d = SimpleNamespace(
        batch=dict(
            advantages=a.clone(),
            response_mask=torch.ones_like(a),
            responses=torch.arange(14).repeat(8, 1),
        )
    )
    info = pc.apply_pairs(d, mm, rows, rho=0.25)
    expected = a.clone()
    for i in [0, 2, 3, 4, 5, 6, 7]:
        w = min(1.0, v / 0.07)
        expected[i, 1:3] += 0.15 * w * abs(a[i, 0])
        expected[i, 7:11] += 0.225 * w * abs(a[i, 0])
    torch.testing.assert_close(d.batch["advantages"], expected)
    assert info["relative"] and info["strength"] == 0.3 and info["tau_v"] == 0.07
    assert info["mass"] == pytest.approx(info["intended_mass"], abs=2e-5)

@pytest.mark.parametrize("reason,over", [("invalid",True),("length",False)])
def test_mask_on_real_driver(reason,over,tmp_path,monkeypatch):
    for key,val in dict(CAPTION_SUCCESS_COST=0,CAPTION_SUCCESS_COST_GATE='raw_all_correct',CAPTION_SUCCESS_COST_ALPHA=sc.ALPHA,CAPTION_MASK_OVERTURN=1,CAPTION_MASK_TRUNCATED=1,CAPTION_EXCLUDE_GROUP_STATS=1,SHADOW_EVIDENCE=tmp_path,FW_VARIANT='full',FW_RHO=0.25,FW_PLACEMENT='joint',FW_STRENGTH=.30,FW_TAU_V=.07).items():
        monkeypatch.setenv(key,str(val))
    monkeypatch.setattr(pc,'__file__',str(tmp_path/'runtime/formal_v1/code_grpo/path_credit.py'))
    (tmp_path/'step1_parity.json').write_text('{"max_abs_diff":0.0,"histories":29}')
    scores=[1,1,1,1,0,0,0,0]
    v=torch.tensor(scores[:-1],dtype=torch.float32)
    base=torch.zeros((8,14))
    base[:7]=((v-v.mean())/(v.std()+1e-6))[:,None]
    mask=torch.ones_like(base,dtype=torch.bool)
    mask[7]=False
    data=SimpleNamespace(batch=dict(advantages=base.clone(),responses=torch.arange(14).repeat(8,1),response_mask=mask),non_tensor_batch={'uid':['q']*8})
    mm=[]
    for i,y in enumerate(scores):
        n=5 if i==7 else 2
        j=fake(i,'baseline' if i==7 else 'ready')
        j.update(Y=y,excluded=i==7)
        mm.append(dict(caption_qid='q',caption_recipe=dict(boxes=[0]*n),caption_grid=[1]*(n+1),caption_excluded=i==7,caption_terminal=reason if i==7 else 'answer',caption_last_round_grounding=over and i==7,caption_gen_tokens=14,excluded_last_ids=None,joint=j))
    sc.apply(data,mm,scores,1)
    rec=list(map(json.loads,(tmp_path/'cost_rollouts.jsonl').open()))
    assert rec[7]['policy_tokens']==0 and 'fw' not in rec[7] and not data.batch['advantages'][7].any()
    assert all('fw' in x for x in rec[:7])
    assert sc.corrections([1]*7+[0],[1,2]*4,[False]*7+[True],False)==(False,[0.]*8)
