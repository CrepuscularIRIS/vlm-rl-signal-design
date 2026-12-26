"""Positive evidence. Pure per-path arithmetic, independent of the trainer."""
from dataclasses import dataclass
from math import fsum, isfinite
from typing import Sequence


@dataclass(frozen=True)
class Allocation:
    gain: tuple[float, ...]       # observed E, before normalization
    immediate: tuple[float, ...]  # mass on each request
    donated: tuple[float, ...]    # sent to its immediate predecessor
    delayed: tuple[float, ...]    # mass on each request
    per_token_i: tuple[float, ...]
    per_token_d: tuple[float, ...]


def allocate(gold: Sequence[float], lengths: Sequence[int], *,
             rho: float = .25, beta: float = 1., normalize: bool = True) -> Allocation:
    """Input G0..GT, LT joint request token counts. Eligibility stays with caller."""
    if not (0 <= rho <= 1 and isfinite(beta) and beta >= 0):
        raise ValueError("invalid time share or budget")
    if len(gold) != len(lengths) + 1 or any(not 0 <= p <= 1 for p in gold):
        raise ValueError("expected one probability per state including the original")
    if any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError("empty or invalid joint mask")
    gain = tuple(max(0., b-a) for a, b in zip(gold, gold[1:]))
    total = fsum(gain)
    denom = total if normalize and total else 1.
    immediate = tuple(beta * (e/denom) for e in gain)
    # Read from the original allocation only. A received share cannot be sent on.
    donated = tuple(rho * c if i else 0. for i, c in enumerate(immediate))
    incoming = donated[1:] + (0.,)
    delayed = tuple((c-d)+u for c,d,u in zip(immediate, donated, incoming))
    return Allocation(gain, immediate, donated, delayed,
                      tuple(c/n for c,n in zip(immediate, lengths)),
                      tuple(c/n for c,n in zip(delayed, lengths)))


def from_ledger(row: dict, **kwargs) -> Allocation | None:
    """Fail closed outside original mixed-group successful multi-crop support."""
    if row['Y'] != 1 or row['raw_all'] or row['excluded'] or row['C'] < 2:
        return None
    fw = row.get('fw')
    if row.get('fw_status') != 'ready' or not fw:
        return None
    if len(fw['lengths']) != row['C'] or row['kind'] not in ('G2','G4'):
        raise ValueError("unexpected record")
    return allocate(fw['gold'], fw['lengths'], **kwargs)
