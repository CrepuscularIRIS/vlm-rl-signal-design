"""Fixed-action complementarity. Score arithmetic only, no rollout or policy update."""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Credit:
    immediate: float
    delayed: Optional[float]
    combined: float
    real_gain: Optional[float]
    masked_gain: Optional[float]
    final_gap: Optional[float]


def credit(previous, now, masked_now, *, future=None, masked_future=None,
           scale="prob", last=False):
    """Supply probabilities OR full-vocabulary gold logp throughout a window.

    Both masked states hide only observation t. The same real observation t+1
    and standardized request must be used for the two future inputs.
    A missing read is an error. Only an explicit final action skips both reads.
    """
    if scale not in ("prob", "trace"):
        raise ValueError("scale must be prob or trace")

    def score(x):
        if x is None or not math.isfinite(x):
            raise ValueError("missing or nonfinite read")
        if scale == "trace":
            if x > 0:
                raise ValueError("TRACE requires log probabilities <= 0")
            return -math.log(0.1 - x)
        if not 0 <= x <= 1:
            raise ValueError("probability must be in [0, 1]")
        return x

    prev, a, b = map(score, (previous, now, masked_now))
    immediate = max(0., a - max(prev, b))
    if last:
        if future is not None or masked_future is not None:
            raise ValueError("last observation cannot have a future pair")
        return Credit(immediate, None, immediate, None, None, None)
    c, d = score(future), score(masked_future)
    real, masked = c - a, d - b
    delayed = max(0., real - max(0., masked))
    return Credit(immediate, delayed, max(immediate, delayed), real, masked, c - d)
