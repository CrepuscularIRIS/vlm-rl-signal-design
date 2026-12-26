"""CPU reference for CARTER v1 Eqs. 1-7. One query per call, no model or optimizer."""
from dataclasses import dataclass
from math import fsum, sqrt


def need_label(valid_tool_free_outcomes):
    ys = tuple(valid_tool_free_outcomes)
    if len(ys) != 8 or any(y not in (0, 1) for y in ys):
        raise ValueError("expected eight valid binary outcomes without tools")
    return int(not any(ys))


def guide_probability(p_need):
    if not 0 <= p_need <= 1:
        raise ValueError("invalid probability")
    return 1.0 if p_need <= .01 else (.5 if p_need < .5 else 0.0)


def guided_group(p_need, uniform):
    """Draw uniform once BEFORE generating the whole group, not per trajectory."""
    if not 0 <= uniform < 1:
        raise ValueError("expected U[0,1)")
    return uniform < guide_probability(p_need)


@dataclass(frozen=True)
class Path:
    y: int
    calls: int
    valid_end: bool = True  # normal termination with valid answer
    attempted: bool = False
    code: bool = False
    retained: bool = True


@dataclass(frozen=True)
class Result:
    outcome: tuple
    auxiliary: tuple
    total: tuple
    reference: object


def advantage(group, *, guided, past_min=None, ddof=0):
    """Pass the historical qualified minimum for this exact query, if any.
    Caller owns filtering and history persistence. No auto-update across queries.
    Outcome statistics use the full group. Retention only gates auxiliary terms.
    """
    g = tuple(group)
    if len(g) < 2 or ddof not in (0, 1):
        raise ValueError("need a group and ddof 0 or 1")
    costs = [r.calls for r in g] + ([] if past_min is None else [past_min])
    if any(r.y not in (0, 1) for r in g) or any(type(m) is not int or m < 0 for m in costs):
        raise ValueError("invalid outcome or invocation count")
    mu = sum(r.y for r in g) / len(g)
    sd = sqrt(fsum((r.y - mu)**2 for r in g) / (len(g) - ddof))
    base = tuple((r.y - mu) / (sd + 1e-6) for r in g)
    eligible = [i for i, r in enumerate(g) if r.retained and r.y and (guided or r.valid_end)]
    aux = [0.0] * len(g)
    n = None
    if eligible:
        if guided:
            scale = .2
            scores = [float(r.valid_end and not (r.calls or r.attempted or r.code))
                      for r in (g[i] for i in eligible)]
        else:
            scale = .1
            n = min([g[i].calls for i in eligible] + ([] if past_min is None else [past_min]))
            scores = [1 / (1 + (max(0, g[i].calls - n) / (n + 1))**2) for i in eligible]
        avg = fsum(scores) / len(scores)
        for i, score in zip(eligible, scores):
            aux[i] = scale * (score - avg)
    return Result(base, tuple(aux), tuple(a + b for a, b in zip(base, aux)), n)


if __name__ == "__main__":
    g = [Path(1, m) for m in [0, 1, 3]] + [Path(0, m) for m in range(5)]
    for guided in (False, True):
        result = advantage(g, guided=guided)
        print("AA" if guided else "EA", "aux", [round(v, 5) for v in result.auxiliary])
