"""Terminal-conditioned return and class-centered potential for G4."""
from collections import defaultdict
import os
from statistics import mean, stdev

from gamma_pbrs import STD_FLOOR, write_turn_advantages


def enabled():
    return os.getenv("CAPTION_TCR_PBRS") == "1"


def turn_credit(rewards, uids, excluded, cropped, draws, words, terminals):
    groups = defaultdict(list)
    rows = []
    for i, (uid, skip, y, actions, probes, labels, terminal) in enumerate(
            zip(uids, excluded, rewards, cropped, draws, words, terminals, strict=True)):
        q = [mean(ds) if ds else 0. for ds in probes]
        turns = []
        for t, (crop, ds, word) in enumerate(zip(actions, probes, labels, strict=True)):
            f = None
            if t + 1 < len(q):
                f = q[t + 1] - q[t]
            elif terminal == "answer":
                f = y - q[t]
            turns.append(dict(t=t + 1, crop=crop, word=word, q=q[t], q_draws=ds, F=f, A=0.))
        # G0 also retains invalid terminal completions. Use their last observed boundary, as in the V7 replay.
        rows.append(dict(R_tilde=q[-1] if q else None, group_std=0., turn_credit=turns))
        if not skip:
            if not q:
                raise ValueError("Retained G4 trajectory has no observed boundary")
            groups[uid].append(i)

    for members in groups.values():
        ys = [rewards[i] for i in members]
        y_center = mean(ys)
        r_center = mean(rows[i]["R_tilde"] for i in members)
        sigma = stdev(ys) if len(set(ys)) > 1 else 0.
        scale = max(sigma, STD_FLOOR)
        classes = defaultdict(list)
        for i in members:
            rows[i]["group_std"] = sigma
            for turn in rows[i]["turn_credit"]:
                classes[turn["t"], turn["crop"]].append(turn["q"])
        potentials = {key: mean(qs) for key, qs in classes.items()}
        for i in members:
            turns = rows[i]["turn_credit"]
            for t, turn in enumerate(turns):
                outcome = rows[i]["R_tilde"] - r_center if t + 1 < len(turns) else rewards[i] - y_center
                centered_q = turn["q"] - potentials[turn["t"], turn["crop"]]
                turn["A"] = (outcome - centered_q) / scale
    return rows


def advantages(stock, mask, spans, rewards, uids, excluded, cropped, draws, words, terminals, *,
               g0_outcome_reference=False):
    if not enabled():
        return stock, None
    if g0_outcome_reference:
        if any(q for row in draws for ds in row for q in ds):
            raise ValueError("The G0 reference requires zero potentials")
        # R̃=Y with zero potential uses the stock result, including G0's epsilon.
        return stock, None
    rows = turn_credit(rewards, uids, excluded, cropped, draws, words, terminals)
    return write_turn_advantages(stock, mask, spans, rows), rows
