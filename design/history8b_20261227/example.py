"""Reproduce section 7 with the actual training functions. CPU only."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "runtime/formal_v1/code_grpo"))
from lowres_credit import candidates, route


def example(stock):
    gold = [.10, .30, .30, .50]
    log_gold = list(map(math.log, gold))
    sizes = [80, 40, 60]
    # candidates returns 0-based indices of the later request.
    assert candidates(gold, "G2") == [2]
    low = dict(second=3, ld=.40)
    imm, a = route(gold, log_gold, low, sizes, stock, 0.)
    low["hist_log"] = [[math.log(x), math.log(y)] for x, y in [(.25, .39), (.27, .46)]]
    full, b = route(gold, log_gold, low, sizes, stock, .25)
    assert b["receiver"] == 1 and math.isclose(b["actual_rho"], .08)
    assert math.isclose(b["prob_increment"], .032)
    assert math.isclose(a["requested_mass"], b["requested_mass"])
    for name, delta, expected in (("Immediate", imm, [0, 0, .24]),
                                  ("Full", full, [.0144, 0, .2208])):
        assert all(math.isclose(x, y) for x, y in zip(delta, expected, strict=True))
        total = sum(n * x for n, x in zip(sizes, delta, strict=True))
        assert math.isclose(total, 14.4)
        print(name, stock, [round(stock + x, 5) for x in delta], "mass", round(total, 6))


if __name__ == "__main__":
    example(.8)
    example(-.8)
