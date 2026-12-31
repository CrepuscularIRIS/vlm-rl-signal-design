"""V7 on G0 group membership and assistant-only response offsets."""
from collections import defaultdict
import math
import os

import torch


def tool_settings():
    beta = float(os.getenv("CAPTION_PBRS_DELTA_BETA", "0"))
    sigma = float(os.getenv("CAPTION_PBRS_SIGMA_TOOL", "1"))
    if not math.isfinite(beta) or beta < 0 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Invalid PBRS delta scale")
    return beta, sigma


def compute_v7(g0, rewards, uids, excluded, qs, spans, cropped, mask, coefficient, beta, sigma_tool, eps=1e-6):
    """Return token advantages and per-turn audit values without mutating input tensors."""
    if not coefficient and not beta:
        return g0, None
    groups = defaultdict(list)
    delta = []
    audit = []
    for i, (uid, skip, q, turns, crop) in enumerate(zip(uids, excluded, qs, spans, cropped, strict=True)):
        if not len(q) == len(turns) == len(crop) or not q or q[0] != 0:
            raise ValueError("V7 requires one potential per assistant span and a shared zero at the root")
        if not skip and any(crop[t] and t+1 == len(q) for t in range(len(q))):
            raise ValueError("An admitted crop is missing its following decision boundary")
        raw = [q[t+1]-q[t] if crop[t] and t+1 < len(q) else None for t in range(len(q))]
        delta.append(raw)
        audit.append([dict(delta=d, delta_center=0., P=0., D=0., A=0.) for d in raw])
        if not skip:
            groups[uid].append(i)

    out = g0.clone()
    for members in groups.values():
        if len(members) < 2:
            continue
        sigma = rewards[members].std().item()
        if sigma == 0:
            continue
        n_turns = max(len(qs[i]) for i in members)
        padded = [[qs[i][min(t,len(qs[i])-1)] for t in range(n_turns)] for i in members]
        q_bar = [sum(values)/len(members) for values in zip(*padded, strict=True)]
        crop_by_turn = [[delta[i][t] for i in members if t<len(delta[i]) and delta[i][t] is not None]
                        for t in range(n_turns)]
        deltas_bar = [sum(ds)/len(ds) if len(ds)>=2 else None for ds in crop_by_turn]
        for j,i in enumerate(members):
            for start,end,t in spans[i]:
                if start==end:
                    continue
                d = delta[i][t]
                mean_d = deltas_bar[t]
                centered = d-mean_d if d is not None and mean_d is not None else 0.
                p = g0[i,start].item() - coefficient*(padded[j][t]-q_bar[t])/(sigma+eps)
                tool = beta*centered/sigma_tool
                result = p+tool
                out[i,start:end] = result*mask[i,start:end]
                audit[i][t].update(delta_center=centered,P=p,D=tool,A=result)
    return out,audit
