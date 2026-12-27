"""K=1 evidence credit on an already rolled-out path. No decoding or optimization."""

from math import isfinite
from PIL import Image

TAU = {"G2": 0.06209738914294238, "G4": 0.01}


def lowres(image):
    """Match action_gate_probe_20261225_v1/action_gate.py:degrade."""
    size = tuple(max(2, round(n / 16)) for n in image.size)
    return image.resize(size, Image.Resampling.BOX).resize(
        image.size, Image.Resampling.BILINEAR
    )


def _valid(values):
    if not all(isfinite(x) and 0 <= x <= 1 for x in values):
        raise ValueError(
            "Gold needs a finite probability, including exp(mean logp) for G4"
        )


def value(now, hd, ld):
    _valid((now, hd, ld))
    return max(0.0, hd - max(now, ld))


def candidates(p, kind):
    _valid(p)
    if not 3 <= len(p) <= 6:
        raise ValueError("invalid trace length")
    tau = TAU[kind]
    return [
        j
        for j in range(1, len(p) - 1)
        if abs(p[j] - p[j - 1]) <= tau and p[j + 1] > max(p[j], p[j - 1]) + tau
    ]


def attach(rows, requests, reader):
    """Re-use precisely the HD prefix and scoring backend. No future tokens."""
    targets = []
    for row in rows:
        if row["status"] != "ready":
            continue
        hits = candidates(row["gold"], row["kind"])
        if hits:
            t = hits[0] + 1
            targets.append((row, t, requests[row["_slots"][t]]))
        del row["_slots"]
    targets.sort(key=lambda a: len(a[2][0]), reverse=True)
    for start in range(0, len(targets), 32):
        part = targets[start : start + 32]
        jobs = []
        for row, t, (ids, grid, images, k, target, cap) in part:
            assert (
                k == t
                and len(grid) == len(images) == t + 1
                and target["group"] == row["kind"]
            )
            jobs.append((ids, grid, [*images[:-1], lowres(images[-1])], k, target, cap))
        for (row, t, _), result in zip(part, reader(jobs), strict=True):
            if result is None:
                raise ArithmeticError("missing low resolution Gold")
            ld = float(result[0])
            _valid([ld])
            row["lowres"] = {"second": t, "ld": ld}
    return len(targets)


def allocate(p, kind, lengths, rho, ld):
    if rho not in (0.0, 0.25) or len(lengths) + 1 != len(p) or min(lengths) <= 0:
        raise ValueError("invalid allocation")
    hits = candidates(p, kind)
    if bool(hits) != (ld is not None):
        raise ValueError("LD must exist exactly on selected pairs")
    out = [0.0] * len(lengths)
    if hits:
        j = hits[0]
        v = value(p[j], p[j + 1], ld)
        out[j - 1] = rho * v
        out[j] = (1 - rho) * v
    return hits, out
