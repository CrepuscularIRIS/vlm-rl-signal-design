"""Map the protocol-selected action back to the sampled UTF-8 token ledger."""
from bisect import bisect_left, bisect_right
from hashlib import sha256
from itertools import accumulate
import json
import os
from pathlib import Path
import re


def locate(pieces, parsed, offset, byte_decoder):
    from caption_v3 import GROUND, THINK
    encoded = [s.encode() if s.startswith('<') and s.endswith('>') else
               bytes(byte_decoder[c] for c in s) for s in pieces]
    raw = b''.join(encoded)
    normalized = parsed['text']
    thinks = list(THINK.finditer(normalized))
    if len(thinks) != 1:
        raise ValueError('Expected exactly one protocol-normalized think block')
    # parse_step removes THINK before looking for GROUND. Keep original positions.
    think = thinks[0]
    actions = list(GROUND.finditer(normalized, 0, think.start()))
    actions.extend(GROUND.finditer(normalized, think.end()))
    if len(actions) != 1:
        raise ValueError('Unable to locate one accepted grounding outside the think block')
    action = actions[0]
    payload = json.loads(action[1])
    assert set(payload) == {'source','bbox_2d'}
    assert str(payload['source']) == parsed['source']
    assert len(parsed['bbox']) == 4 and list(map(float,payload['bbox_2d'])) == parsed['bbox']

    # Caption tag normalization or stripped generation sentinels can shift offsets.
    # Recover the exact action bytes; account for identical text quoted in a caption.
    literal = action[0].encode()
    copies = list(re.finditer(re.escape(literal), raw))
    if len(copies) != normalized.count(action[0]):
        raise ValueError(f'Grounding byte alignment failed for turn {sha256(raw).hexdigest()}')
    copy = copies[normalized[:action.start()].count(action[0])]
    lo = copy.start() + len(b'<grounding>')
    hi = copy.end() - len(b'</grounding>')
    assert raw[lo:hi] == action[1].encode()
    edges = [0,*accumulate(map(len,encoded))]
    a = bisect_left(edges,lo)
    b = bisect_right(edges,hi)-1
    assert a < b and lo <= edges[a] < edges[b] <= hi

    reason = []
    if payload['bbox_2d'] != parsed['bbox']:
        reason.append('bbox_numeric_conversion')
    if raw.rfind(b'<grounding>') != copy.start():
        reason.append('protocol_selected_earlier_block')
    if reason and os.environ.get('SHADOW_EVIDENCE'):
        with (Path(os.environ['SHADOW_EVIDENCE'])/f'ground_span_{os.getpid()}.jsonl').open('a') as out:
            out.write(json.dumps(dict(reasons=reason,raw_sha=sha256(raw).hexdigest(),
                                      raw_bbox=payload['bbox_2d'],parsed_bbox=parsed['bbox'],
                                      source=parsed['source'],span=[offset+a,offset+b]))+'\n')
    return offset+a,offset+b
