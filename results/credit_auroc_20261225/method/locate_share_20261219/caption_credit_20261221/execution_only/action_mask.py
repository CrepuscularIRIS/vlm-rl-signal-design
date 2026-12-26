"""CPU reference for one delivered Caption v5.1 request. No policy or protocol changes."""
from dataclasses import dataclass
from itertools import accumulate
import math
import re

from fw_layout import window
from g0 import BYTE

SOURCE = re.compile(rb'"source"\s*:\s*"(original_image|observation_[1-9]\d*)"')


@dataclass(frozen=True)
class Selection:
    box: tuple
    source: tuple
    ids: tuple

    @property
    def positions(self):
        return tuple(sorted(self.box + self.source))


def select(tok, ids, offset, step, parsed, admitted):
    """Use sampled token IDs. Caller passes the accepted JSON span for a delivered crop."""
    if step < 1 or offset < 0:
        raise ValueError("bad offset or step")
    # Reuse the original exact-byte check for accepted grounding and four numbers.
    verified = window(tok, ids, offset, step, parsed, admitted)
    if parsed["source"] != "original_image" and parsed["source"] not in {
        f"observation_{i}" for i in range(1, step)
    }:
        raise ValueError("source not available")
    parts = [
        t.encode() if t.startswith("<") and t.endswith(">") else bytes(BYTE[c] for c in t)
        for t in tok.convert_ids_to_tokens(ids)
    ]
    raw = b"".join(parts)
    edges = [0, *accumulate(map(len, parts))]
    # Search only after the body. A view cited inside a caption is never the action.
    start = raw.index(b"<grounding>", raw.index(b"</think>")) + len(b"<grounding>")
    end = raw.index(b"</grounding>", start)
    matches = list(SOURCE.finditer(raw, start, end))
    if len(matches) != 1 or matches[0][1].decode() != parsed["source"]:
        raise ValueError("ambiguous source")
    source = ()
    if step > 1:
        lo, hi = matches[0].span(1)
        if lo not in edges or hi not in edges:
            raise ValueError("source crosses token boundary")
        source = tuple(range(offset + edges.index(lo), offset + edges.index(hi)))
    box = tuple(verified["box"])
    ix = sorted(box + source)
    if len(ix) != len(set(ix)) or not admitted[0] <= ix[0] <= ix[-1] < admitted[1]:
        raise ValueError("outside accepted span or overlapping fields")
    return Selection(box, source, tuple(ids[i-offset] for i in ix))


def project(advantages, responses, policy_mask, selections, z):
    """Project a single row. Input advantages already include B0 exactly once."""
    if len(selections) != len(z) or not len(advantages) == len(responses) == len(policy_mask):
        raise ValueError("length mismatch")
    out = advantages.clone()
    last = -1
    for sel, weight in zip(selections, z, strict=True):
        ix = list(sel.positions)
        if not math.isfinite(weight) or abs(weight) > 5 or not ix or not last < ix[0] <= ix[-1] < len(out):
            raise ValueError("invalid weight or range")
        if tuple(responses[ix].tolist()) != sel.ids or not policy_mask[ix].all():
            raise ValueError("sampled token alignment failed")
        # Same float32 rounding as the old driver, with one coefficient per eligible token.
        out[ix] = out.new_tensor([float(advantages[i]) + weight for i in ix])
        last = ix[-1]
    return out

