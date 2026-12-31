"""S1: pair-excluded first-window state baseline, with the official outcome reward."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import os

import numpy as np
from scipy.ndimage import label


def enabled(n):
    return os.environ.get("CAPTION_TREE_CREDIT") == "1" and n == 8


def metadata(state, tokenizer):
    segments = state["segments"]
    assert segments and segments[0][1]
    views = [tuple(map(int, box)) for box in state["env"].boxes]
    end = len(segments[0][0])
    if len(segments) > 1:
        assert not segments[1][1]
        end += len(segments[1][0])
    return {"views": views, "end": end}


def pair_keys(views, scores):
    """Keys of both endpoints use the same consensus excluding both trajectories."""
    g = len(views)
    assert all(v and tuple(v[0]) == tuple(views[0][0]) for v in views)
    boxes = [b for v in views for b in v]
    xs = sorted({b[k] for b in boxes for k in (0, 2)})
    ys = sorted({b[k] for b in boxes for k in (1, 3)})
    ix = {x:i for i,x in enumerate(xs)}
    iy = {y:i for i,y in enumerate(ys)}
    areas = np.outer(np.diff(xs),np.diff(ys))
    mass = np.zeros((g,*areas.shape), dtype=np.int8)
    first = []
    original_area = areas.sum()
    for i, seq in enumerate(views):
        first.append(None)
        for t, (x,y,X,Y) in enumerate(seq[1:]):
            region = np.s_[ix[x]:ix[X],iy[y]:iy[Y]]
            if t == 0:
                first[i] = region
            if scores[i] and 4*(X-x)*(Y-y) <= original_area:
                mass[i][region] = 1
    votes = mass.sum(axis=0)
    links = [[] for _ in views]
    for i,j in combinations(range(g),2):
        if first[i] is None or first[j] is None:
            continue
        consensus = votes - mass[i] - mass[j] >= 2
        if not consensus.any():
            continue
        components, count = label(consensus)
        totals = np.bincount(components.ravel(), weights=areas.ravel(), minlength=count+1)[1:]
        def key(region):
            covered = np.bincount(components[region].ravel(), weights=areas[region].ravel(), minlength=count+1)[1:]
            if not covered.any():
                return "miss"
            if np.any(2*covered >= totals):
                return "hit"
            return "unknown"
        k = key(first[i])
        if k != "unknown" and k == key(first[j]):
            links[i].append((j,k))
            links[j].append((i,k))
    return links


def baselines(views, scores):
    g = len(scores)
    root = [(sum(scores)-y)/(g-1) for y in scores]
    links = pair_keys(views,scores)
    post = [(sum(scores[j] for j,k in peers)+2*b)/(len(peers)+2) for b,peers in zip(root,links)]
    return root,post,links


def apply_live(data, mm, scores, excluded):
    import torch
    groups = defaultdict(list)
    for i,m in enumerate(mm):
        groups[m["caption_qid"]].append(i)
    step = getattr(apply_live,"step",0)+1
    expected = (Path(os.environ["SHADOW_PASS_ORDER"])/"pass1_uids.txt").read_text().splitlines()[256*(step-1):256*step]
    assert set(expected)==set(groups) and set(scores)<={0.,1.}
    mask = data.batch["response_mask"].bool()
    adv = data.batch["advantages"].clone()
    assert torch.equal(adv,data.batch["returns"])
    counts = Counter(groups=len(groups))
    records = []
    for uid,group in groups.items():
        assert len(group)==8
        ids = [i for i in group if not excluded[i]]
        y = [scores[i] for i in ids]
        if len(set(y)) != 2:
            continue
        counts["mixed"] += 1
        meta = [mm[i]["caption_tree"] for i in ids]
        views = [m["views"] for m in meta]
        root,post,links = baselines(views,y)
        mean_y = sum(y)/len(y)
        discord_miss = any(k=="miss" and y[j]!=y[a] for a,ls in enumerate(links) for j,k in ls)
        counts["discordant_miss_groups"] += discord_miss
        for a,i in enumerate(ids):
            # Reuse native group scale and eps. Native numerator is Y - full-group mean.
            row = adv[i]
            boundary = meta[a]["end"]
            root_ratio = (y[a]-root[a])/(y[a]-mean_y)
            post_ratio = (y[a]-post[a])/(y[a]-mean_y)
            assert root_ratio>0 and post_ratio>0
            row[:boundary] *= root_ratio
            row[boundary:] *= post_ratio
            if abs(post[a]-root[a])>1e-12:
                counts["suffix_adjusted_tokens"] += int(mask[i,boundary:].sum())
        records.append(dict(uid=uid,slots=ids,y=y,views=views,ends=[m["end"] for m in meta],root=root,post=post,peers=links))
    assert torch.isfinite(adv).all() and not adv.masked_select(~mask).count_nonzero()
    data.batch["advantages"] = adv
    data.batch["returns"] = adv.clone()
    counts["adv_nonzero_token_share"] = float(adv.count_nonzero())/max(1,int(mask.sum()))
    out=Path(os.environ["SHADOW_EVIDENCE"])
    with (out/f"strata_step{step:02d}.jsonl").open("x") as f:
        for record in records:
            f.write(json.dumps(record)+"\n")
    with (out/"live_credit.jsonl").open("a") as f:
        f.write(json.dumps(dict(step=step,funnel=counts))+"\n")
    apply_live.step=step
