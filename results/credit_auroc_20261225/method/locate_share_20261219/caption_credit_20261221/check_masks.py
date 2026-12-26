"""Read-only check of the signed builder and hypothetical source spans. No policy updates."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "ideaspark_run/condition-continue-credit"
K = D / "sg_hybrid_k0_uncentered_20261220_v1/runtime/formal_v1/code_grpo"
sys.path.insert(0, str(D / "signed_gold_20261218"))
from build_signed import build

TOK = D / "history_conditioned_credit_20261209/acquisition_ranking_audit/inputs/tokenizer.json"
assert hashlib.sha256(TOK.read_bytes()).hexdigest() == "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506"
tokenizer = Tokenizer.from_file(str(TOK))


class Adapter:
    def convert_ids_to_tokens(self, ids):
        return [tokenizer.id_to_token(i) for i in ids]


def calls(snapshot):
    with gzip.open(snapshot) as f:
        for row in map(json.loads, f):
            if "uid" in row:
                for i, turn in enumerate(row["turns"][:row["n_crops"]], 1):
                    yield i, turn["text"], turn["parsed"]["source"]


def audit(snapshot):
    with tempfile.TemporaryDirectory() as tmp:
        code = build(tmp)
        sys.path[:0] = [str(code), str(ROOT / "publications/vlm-caption-trajectories/code/reference")]
        import caption_v51 as proto
        from g0 import grounding_span
        from fw_layout import window
        base = (K / "fw_layout.py").read_bytes()
        fixed = (code / "fw_layout.py").read_bytes()
        assert fixed.replace(b', re.IGNORECASE)', b')', 1) == base and fixed != base
        old = {}
        exec(compile(base, "archived_layout", "exec"), old)
        stats = Counter()
        counts = Counter()
        failures = Counter()
        tok = Adapter()
        for k, text, src in calls(snapshot):
            stats["delivered"] += 1
            p = proto.parse_step(text)
            assert p["source"] == src
            enc = tokenizer.encode(text, add_special_tokens=False)
            ids = enc.ids
            span = grounding_span(tok.convert_ids_to_tokens(ids), p, 0)
            args = tok, ids, 0, k, p, span
            a = old["window"](*args)
            b = window(*args)
            assert b["box"] == a["box"] and set(b["caption"]) <= set(a["caption"])
            assert tokenizer.decode(ids, skip_special_tokens=False) == text
            if a["caption"] != b["caption"]:
                stats["changed"] += 1
                stats["removed"] += len(a["caption"]) - len(b["caption"])
            cap = tokenizer.decode([ids[i] for i in b["caption"]], skip_special_tokens=False)
            assert not re.search(r"observation_\d+|original_image", cap, re.I)
            nc, nx = len(b["caption"]), len(b["box"])
            stats["caption"] += nc
            stats["box"] += nx
            if k == 1:
                assert src == "original_image"
                stats["first"] += 1
                continue
            # Diagnostic only. Offsets refer to the original evaluation string, never to sampled training IDs.
            assert src == "original_image" or (src.startswith("observation_") and 0 < int(src[12:]) < k)
            stats["eligible"] += 1
            start = text.rindex("<grounding>")
            m = re.search(r'"source"\s*:\s*"(original_image|observation_\d+)"', text[start:])
            assert m and m[1] == src
            lo, hi = [start + i for i in m.span(1)]
            ix = [i for i, (l, r) in enumerate(enc.offsets) if lo <= l < r <= hi]
            if not ix or tokenizer.decode([ids[i] for i in ix], skip_special_tokens=False) != src:
                failures[src] += 1
                continue
            assert not set(ix).intersection(b["caption"] + b["box"])
            ns = len(ix)
            counts[("root" if src == "original_image" else "observation", ns)] += 1
            stats["source"] += ns
            stats["eligible_body_box"] += nc + nx
            stats["eligible_box"] += nx
            # Per-turn geometry budget stays at nx*|z|. The first turn is unchanged.
            for z in [-5., -.03, 0., .12, 5.]:
                q = z * nx / (nx + ns)
                assert abs(q) <= abs(z) + 1e-12
                assert math.isclose(nc*abs(z)+(nx+ns)*abs(q), (nc+nx)*abs(z))
        print(json.dumps({"counts":dict(stats), "source_lengths":{str(k):v for k,v in counts.items()},
                          "source_boundary_failures":dict(failures),
                          "layout_sha256":hashlib.sha256(fixed).hexdigest()}, indent=2))
        assert not failures and stats["delivered"] and stats["changed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    audit(parser.parse_args().snapshot)

