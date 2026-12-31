"""Reference only. Compute additive exploration deltas after stock GRPO+B0."""
from math import fsum, isfinite, sqrt


def exploration_delta(outcomes, stock, eligible, gold, *, tie_band, strength=0.10):
    """One G8. Caller passes an eligibility mask and the reader's numerical tolerance.

    Apply the returned deltas only to delivered exploration content.
    Keep all-correct cost and all other base advantages in the caller.
    """
    if not all(len(v) == 8 for v in (outcomes, stock, eligible, gold)):
        raise ValueError("Expected a full G8")
    if not all(y in (0, 1) for y in outcomes):
        raise ValueError("Expected binary outcomes")
    if not (isfinite(tie_band) and tie_band >= 0 and 0 <= strength < 1):
        raise ValueError("Invalid tie band or strength")
    delta = [0.0] * 8
    sides = [[i for i, y in enumerate(outcomes) if y == side and eligible[i]]
             for side in (0, 1)]
    if min(map(len, sides)) < 2:
        return delta
    for side, ids in enumerate(sides):
        if any(gold[i] is None or not isfinite(gold[i]) for i in ids):
            return [0.0] * 8
        if any(not isfinite(stock[i]) or stock[i] * (2*side - 1) <= 0 for i in ids):
            raise ValueError("Wrong GRPO advantage sign")
        scores = [gold[i] for i in ids]
        if max(scores) - min(scores) <= tie_band:
            continue
        mean = fsum(scores) / len(ids)
        std = sqrt(fsum((s - mean)**2 for s in scores) / len(ids))
        if std == 0:
            continue
        for i in ids:
            z = max(-1.0, min(1.0, (gold[i] - mean) / std))
            delta[i] = strength * abs(stock[i]) * z
    return delta
