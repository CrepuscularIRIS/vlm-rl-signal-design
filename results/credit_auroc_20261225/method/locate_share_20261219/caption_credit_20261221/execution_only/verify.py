"""Local CPU checks. Uses existing training scalars and separate evaluation text fixtures."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
M = HERE.parents[1]
ROOT = M.parents[1]
D = ROOT / "ideaspark_run/condition-continue-credit"
R = D / "sg_hybrid_k0_uncentered_20261220_v1/runtime/formal_v1/code_grpo"
sys.path[:0] = [str(R), str(ROOT / "publications/vlm-caption-trajectories/code/reference")]
import caption_v51 as proto
from g0 import grounding_span
from path_credit import normalize
from success_cost import corrections
from action_mask import select, project


class Tokens:
    raw = Tokenizer.from_file(str(D / "history_conditioned_credit_20261209/acquisition_ranking_audit/inputs/tokenizer.json"))

    def convert_ids_to_tokens(self, ids):
        return [self.raw.id_to_token(x) for x in ids]


tok = Tokens()


def masks(text, k, off):
    p = proto.parse_step(text)
    ids = tok.raw.encode(text, add_special_tokens=False).ids
    admitted = grounding_span(tok.convert_ids_to_tokens(ids), p, off)
    sel = select(tok, ids, off, k, p, admitted)
    field = lambda ix: tok.raw.decode([ids[i-off] for i in ix], skip_special_tokens=False)
    assert field(sel.source) == (p["source"] if k > 1 else "")
    import re
    numbers = re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', text.split("</think>")[-1])[1]
    assert field(sel.box) == "".join(numbers.replace(",", "").split())
    return ids, sel


def check_scalars():
    paths = M / "normalization_20261220/uncentered_step4/sample.jsonl.gz"
    groups = defaultdict(list)
    with gzip.open(paths) as f:
        for r in map(json.loads, f):
            groups[r["step"], r["uid"]].append(r)
    counts = Counter()
    for group in groups.values():
        assert len(group) == 8
        _, costs = corrections([r["Y"] for r in group], [r["C"] for r in group],
                               [r["excluded"] for r in group], True)
        for r, cost in zip(group, costs):
            assert math.isclose(r["delta"], cost, abs_tol=1e-7)
        values, recorded = [], []
        for r in group:
            if not r.get("fw"):
                continue
            data = r["fw"]
            phi = data["gold"] if r["kind"] == "G2" else data["log_gold"]
            diff = [b-a for a,b in zip(phi, phi[1:])]
            assert diff == data["progress"] == data["r"] and not any(data["share"])
            values.extend(diff)
            recorded.extend(data["z"])
            counts[r["kind"]] += len(diff)
        assert normalize(values)["z"] == recorded
    return dict(groups=len(groups), rows=8*len(groups), **counts)


def must_reject(fn, phrase):
    try:
        fn()
    except ValueError as e:
        assert phrase in str(e), str(e)
    else:
        raise AssertionError("unexpected acceptance")


def check_projection():
    # Synthetic text and masks with one real G8 group's stored base/z values.
    example = json.loads((M / "formula_notes_20261220/example.json").read_text())
    n = 0
    for row in example["rows"]:
        ids, policy, selected = [], [], []
        for step in range(1, len(row["z"])+1):
            src = "observation_1" if step == 2 else "original_image"
            body = "Check sign." if step == 1 else "Observation_1 is blurred. Inspect 3 letters."
            obj = {"bbox_2d":[0.125,0.10,0.91,0.85], "source":src}
            if step == 3:
                obj = dict(reversed(list(obj.items())))
            text = f"<think>\nStep {step} | locate\n{body}\n</think>\n<grounding>{json.dumps(obj)}</grounding>"
            part, sel = masks(text, step, len(ids))
            ids.extend(part+[888,889])
            policy.extend([True]*len(part)+[False,False])
            selected.append(sel)
        answer = tok.raw.encode(f"<think>Step {len(selected)+1} | commit\nAnswer.</think><answer>A</answer>", add_special_tokens=False).ids
        ids.extend(answer)
        policy.extend([True]*len(answer))
        policy = torch.tensor(policy)
        responses = torch.tensor(ids)
        base = policy.float() * row["base"]
        out = project(base, responses, policy, selected, row["z"])
        expected = base.clone()
        for sel, delta in zip(selected, row["delta"], strict=True):
            expected[list(sel.positions)] = row["base"] + delta
            n += 1
        assert torch.equal(expected,out) and not out[~policy].any()
        bad = responses.clone()
        bad[selected[0].box[0]] += 1
        must_reject(lambda: project(base, bad, policy, selected, row["z"]), "alignment")
        badmask = policy.clone()
        badmask[selected[0].box[0]] = False
        must_reject(lambda: project(base, responses, badmask, selected, row["z"]), "alignment")
        assert torch.equal(project(base, responses, policy, [], []), base)
    for s in ["observation_2", "reference_image_2", "Observation_1"]:
        fake = '<think>Step 2 | locate\nLook here.</think><grounding>{"source":"'+s+'","bbox_2d":[0,0,1,1]}</grounding>'
        must_reject(lambda: masks(fake, 2, 19), "source not available")
    return n


def check_text(snapshot):
    counters = Counter()
    with gzip.open(snapshot) as f:
        for r in map(json.loads, f):
            if "uid" not in r:
                continue
            counters["questions"] += 1
            for k,t in enumerate(r["turns"][:r["n_crops"]], 1):
                _,sel = masks(t["text"], k, 31)
                counters["requests"] += 1
                counters["first" if k==1 else "later_original" if t["parsed"]["source"]=="original_image" else "later_view"] += 1
                counters["box_tokens"] += len(sel.box)
                counters["source_tokens"] += len(sel.source)
                if k <= 5:
                    counters["within_B5_depth"] += 1
                if r["uid"]=="hrbench_4k:88" and k==3:
                    print_case = dict(turn=t["text"], box_tokens=len(sel.box), source_tokens=len(sel.source))
    ref = json.loads((HERE.parent / "masks.json").read_text())["counts"]
    assert counters["requests"]==ref["delivered"] and counters["box_tokens"]==ref["box"] and counters["source_tokens"]==ref["source"]
    return dict(**counters, case=print_case)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("snapshot",type=Path)
    args=parser.parse_args()
    print(json.dumps(dict(training_scalars=check_scalars(), synthetic_projection_turns=check_projection(),
                          retokenized_evaluation=check_text(args.snapshot)), indent=2))

