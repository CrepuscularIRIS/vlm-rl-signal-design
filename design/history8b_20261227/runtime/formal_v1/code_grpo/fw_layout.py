"""Only sampled assistant IDs inside a verified v5.1 crop turn can be selected."""

import json
import math
import re
from itertools import accumulate
from g0 import BYTE
from bbox_credit import BBOX

HEADER = re.compile(rb"<think>\s*Step (\d+) \| (locate|re_examine|fallback)[ \t]*\r?\n")
SOURCE = re.compile(rb'"source"\s*:\s*"(original_image|observation_[1-9]\d*)"')
# Some v5.1 samples append unmatched XML closers after an accepted action.
# Permit only inert closing tags. Do not consume a second action or trailing prose.
CALL = re.compile(
    rb"\s*<grounding>([^<>]+)</grounding>\s*"
    rb"(?:</(?!(?:grounding|answer|think)>)[A-Za-z_][\w.-]*>\s*)*"
    rb"(?:<\|im_end\|>)?\s*",
    re.S,
)


def window(tok, ids, offset, k, parsed, admitted):
    """k is 1-based. Refuse ambiguous byte alignments instead of retokenizing."""
    pieces = tok.convert_ids_to_tokens(ids)
    chunks = [
        s.encode()
        if s.startswith("<") and s.endswith(">")
        else bytes(BYTE[ch] for ch in s)
        for s in pieces
    ]
    raw = b"".join(chunks)
    edges = [0, *accumulate(map(len, chunks))]
    head = HEADER.match(raw.lstrip())
    start = len(raw) - len(raw.lstrip())
    end = raw.find(b"</think>")
    if (
        not head
        or int(head[1]) != k
        or head[2].decode() != parsed.get("behavior")
        or parsed.get("kind") != "grounding"
        or parsed.get("step") != k
        or end < 0
        or raw.count(b"</think>") != 1
    ):
        raise ValueError("turn header")
    call = CALL.fullmatch(raw, end + len(b"</think>"))
    if not call:
        raise ValueError("grounding layout")
    payload = call[1].decode("ascii")
    obj = json.loads(payload)
    if (
        set(obj) != {"source", "bbox_2d"}
        or obj["source"] != parsed.get("source")
        or payload.count('"bbox_2d"') != 1
        or payload.count('"source"') != 1
    ):
        raise ValueError("payload mismatch")
    box = BBOX.search(payload)
    if (
        not box
        or list(map(float, box.groups())) != parsed["bbox"]
        or any(not math.isfinite(float(v)) for v in obj["bbox_2d"])
    ):
        raise ValueError("coordinates mismatch")
    spans = list(zip(edges, edges[1:]))
    # The only accepted action is in CALL, after </think>. Never score body references.
    matches = list(SOURCE.finditer(raw, *call.span(1)))
    if len(matches) != 1 or matches[0][1].decode() != obj["source"]:
        raise ValueError("ambiguous source")
    if obj["source"] != "original_image" and obj["source"] not in {
        f"observation_{j}" for j in range(1,k)
    }:
        raise ValueError("source not available")
    source = []
    if k > 1:
        lo, hi = matches[0].span(1)
        if lo not in edges or hi not in edges:
            raise ValueError("ambiguous source boundary")
        source = list(range(offset + edges.index(lo), offset + edges.index(hi)))
    coords = []
    for j in range(1, 5):
        lo, hi = [call.start(1) + x for x in box.span(j)]
        ix = [i for i, (a, b) in enumerate(spans) if lo <= a < b <= hi]
        if not ix or edges[ix[0]] != lo or edges[ix[-1] + 1] != hi:
            raise ValueError("ambiguous number boundary")
        coords.extend(offset + i for i in ix)
    ix = sorted(coords + source)
    if len(ix)!=len(set(ix)) or not (admitted[0] <= ix[0] <= ix[-1] < admitted[1]):
        raise ValueError("unverified executed action")
    start += head.end()
    caption = [offset+i for i,(a,b) in enumerate(spans)
               if start <= a < b <= end and raw[a:b].strip()]
    if not caption or max(caption)>=min(ix):
        raise ValueError("empty or ambiguous caption")
    ix = caption + ix
    return dict(
        caption=caption,
        source=source,
        box=coords,
        lo=offset,
        hi=offset + len(ids),
        ids=[ids[j - offset] for j in ix],
    )


def layout(s, tok, proto):
    """Return cuts in full input coordinates and masks in padded response coordinates."""
    seg = s["segments"]
    T = len(s["images"]) - 1
    if (
        not 1 <= T <= 5
        or len(seg) not in (2 * T, 2 * T + 1)
        or len(s["grid"]) != T + 1
        or len(s["g0_spans"]) != T
        or len(s["env"].boxes) != T + 1
    ):
        raise ValueError("incomplete delivery")
    root = s["initial_length"]
    cuts = [root]
    masks = []
    off = 0
    for i, (ids, assistant) in enumerate(seg):
        if (
            not ids
            or bool(assistant) != (i % 2 == 0)
            or s["ids"][root + off : root + off + len(ids)] != ids
        ):
            raise ValueError("inconsistent segments")
        if assistant:
            if i < 2 * T:
                parsed = proto.parse_step(tok.decode(ids, skip_special_tokens=True).strip())
                masks.append(window(tok, ids, off, i // 2 + 1, parsed, s["g0_spans"][i // 2]))
        else:
            cuts.append(root + off + len(ids))
        off += len(ids)
    if root + off != len(s["ids"]):
        raise ValueError("trailing IDs")
    return cuts, masks
