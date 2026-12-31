"""Discounted outcome and class-centered turn credit for G3."""
from collections import defaultdict
import os
from statistics import mean, stdev

GAMMA = 0.95
STD_FLOOR = 0.25
DRAWS = 4
PROBE_BLOCK = 64


def enabled():
    return os.getenv("CAPTION_GAMMA_PBRS") == "1"


def all_turn_probes_enabled():
    return enabled() or os.getenv("CAPTION_TCR_PBRS") == "1"


def validate_settings(gamma=GAMMA):
    expected = {"CAPTION_GAMMA": gamma, "CAPTION_STD_FLOOR": STD_FLOOR, "CAPTION_PBRS_K": DRAWS,
                "CAPTION_SKIP_ZERO_ADV": 0, "CAPTION_EXCLUDE_GROUP_STATS": 1}
    for key, value in expected.items():
        if float(os.environ[key]) != value:
            raise ValueError(f"G3 requires {key}={value}")


def turn_credit(rewards, uids, excluded, cropped, draws, words, terminals, gamma=GAMMA):
    """Compute scalar ledger rows independently of layout, padding and tensor device."""
    groups = defaultdict(list)
    returns, rows = [], []
    for i, (y, uid, skip, actions, probes, labels, terminal) in enumerate(
            zip(rewards, uids, excluded, cropped, draws, words, terminals, strict=True)):
        n = sum(actions)
        returns.append(gamma ** n * y)
        qs = [mean(ds) if ds else 0. for ds in probes]
        turns = []
        for t, (crop, ds, word) in enumerate(zip(actions, probes, labels, strict=True)):
            if crop:
                f = gamma * qs[t + 1] - qs[t] if t + 1 < len(qs) else None
            else:
                f = y - qs[t] if terminal == "answer" and t + 1 == len(qs) else None
            turns.append(dict(t=t + 1, crop=crop, word=word, q=qs[t], q_draws=ds, F=f, A=0., rest_crops=n))
            n -= crop
        rows.append(dict(G=returns[-1], group_std=0., turn_credit=turns))
        if not skip:
            groups[uid].append(i)
    for members in groups.values():
        values = [returns[i] for i in members]
        if min(values) == max(values):
            continue
        center, sigma = mean(values), stdev(values)
        classes = defaultdict(list)
        for i in members:
            rows[i]["group_std"] = sigma
            for turn in rows[i]["turn_credit"]:
                classes[turn["t"], turn["crop"]].append(turn["q"])
        potentials = {key: mean(qs) for key, qs in classes.items()}
        for i in members:
            for turn in rows[i]["turn_credit"]:
                potential = turn["q"] - potentials[turn["t"], turn["crop"]]
                outcome = gamma ** turn["rest_crops"] * rewards[i]
                turn["A"] = ((outcome - center) - potential) / max(sigma, STD_FLOOR)
    return rows


def advantages(stock, mask, spans, rewards, uids, excluded, cropped, draws, words, terminals, *, gamma=GAMMA):
    if not enabled() or (gamma == 1. and not any(ds for row in draws for ds in row)):
        return stock, None
    rows = turn_credit(rewards, uids, excluded, cropped, draws, words, terminals, gamma)
    return write_turn_advantages(stock, mask, spans, rows), rows


def write_turn_advantages(stock, mask, spans, rows):
    output = stock.new_zeros(stock.shape)
    for i, (ranges, row) in enumerate(zip(spans, rows, strict=True)):
        for (start, end, index), turn in zip(ranges, row["turn_credit"], strict=True):
            if turn["t"] != index + 1:
                raise ValueError("Turn boundaries are not in rollout order")
            if turn["A"]:
                output[i, start:end] = mask[i, start:end] * turn["A"]
    return output
