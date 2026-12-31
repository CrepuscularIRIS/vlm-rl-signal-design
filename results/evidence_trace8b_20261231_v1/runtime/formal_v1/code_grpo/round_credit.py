"""One-step conditional credit. Each request reads only pre and delivered post."""
from bisect import bisect_left, bisect_right
from itertools import accumulate
from math import fsum, isfinite
import re

from a3_filter import leakage
from g0 import BYTE


def caption_region(tokenizer, tokens, caption, offset):
    if not caption:
        return None
    pieces = tokenizer.convert_ids_to_tokens(tokens)
    encoded = [p.encode() if p.startswith('<') and p.endswith('>') else
               bytes(BYTE[c] for c in p) for p in pieces]
    raw = b''.join(encoded)
    header = re.search(rb'<think>\s*Step\s+\d+\s*\|\s*(?:locate|re_examine|fallback)\b', raw)
    if not header:
        return None
    close = raw.find(b'</think>', header.end())
    if close < 0:
        return None
    needle = caption.strip().encode()
    body = raw[header.end():close]
    if not needle or body.count(needle) != 1:
        return None
    left = header.end() + body.index(needle)
    edges = [0, *accumulate(map(len, encoded))]
    a, b = bisect_left(edges, left), bisect_right(edges, left + len(needle))-1
    return [offset+a, offset+b] if a < b else None


def annotate(tokenizer, tokens, parsed, offset, target, prompt):
    cap = parsed.get('caption') or ''
    span = caption_region(tokenizer, tokens, cap, offset)
    choices = re.findall(r'^(?:\([A-J]\)|[A-J]\.)\s*(.+)$', prompt, re.M)
    return span, leakage(cap, target, choices) or ('unmapped_caption' if span is None else None)


import math
import json
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def load_table():
    return json.loads(Path(__file__).with_name('potential.json').read_text())

def potential(logs,qid):
    t=load_table()
    table=t['tables'][t['fold'][qid]]
    n=len(logs)-1
    assert 1<=n<=5 and all(isfinite(v) and v<=1e-5 for v in logs)
    bins=[min(19,int(math.exp(v)*20)) for v in logs]
    b=[table['p'][k][bins[k]] for k in range(n)]
    phi=[b[0]]+[table['post'][k][bins[k+1]] for k in range(n)]
    out=[]
    for k in range(n):
        score=phi[k+1]-b[k]
        assert abs(score)<=1.0000001
        out.append(dict(before=phi[k],after=phi[k+1],b=b[k],dv=phi[k+1]-phi[k],process=score))
    return out

def apply_row(row,mask,stock,spans,boxes,turns,*,qid,view_only):
    assert view_only and len(spans)==len(boxes) and len(turns)==1+len(spans)
    assert [t['k'] for t in turns]==list(range(len(turns)))
    if not spans:return dict(rounds=[],status='no_crop')
    logs=[turns[1].get('gold_before')]+[t.get('gold_after') for t in turns[1:]]
    active=any(not t['hold'] for t in turns[:-1])
    ok=active and None not in logs
    vals=potential(logs,qid) if ok else [{} for _ in spans]
    rounds=[]; used=[]
    for k,(start,end) in enumerate(spans):
        req=turns[k]
        cap=req['caption_span']
        hold=req['hold'] or (None if ok else 'missing_gold')
        assert req['fields']['kind']=='grounding'
        width=end-start+(cap[1]-cap[0] if cap else 0)
        d=0. if hold else .5*vals[k]['process']
        val=stock+abs(stock)*d
        assert isfinite(val) and (val*stock>0 or val==stock==0)
        if not hold:
            assert cap is not None
            for a,b in (cap,(start,end)):
                assert 0<=a<b<=len(row) and bool(mask[a:b].all()) and bool((row[a:b]==stock).all())
                used.append((a,b))
                row[a:b]=val
        rounds.append(dict(caption=cap,ground=[start,end],width=width,hold=hold,d=d,
                     gain=turns[k+1].get('g'),**vals[k]))
    used.sort()
    assert all(a[1]<=b[0] for a,b in zip(used,used[1:]))
    return dict(rounds=rounds,status='ok' if ok else ('missing_gold' if active else 'filtered'),
                net_mass=fsum(abs(stock)*r['d']*r['width'] for r in rounds))
