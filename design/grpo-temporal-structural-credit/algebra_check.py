"""Exact arithmetic for the four proposed sampling designs; no model calls."""
from fractions import Fraction
from itertools import product
from statistics import mean


def check_tree(outcomes, shape):
    """Paths index the header, execution, and continuation in sampling order."""
    paths = list(product(*(range(width) for width in shape)))
    values = dict(zip(paths, outcomes, strict=True))
    for depth in (2, 1, 0):
        for parent in {path[:depth] for path in paths}:
            children = [parent + (j,) for j in range(shape[depth])]
            values[parent] = mean(values[child] for child in children)
            assert sum(values[child] - values[parent] for child in children) == 0

    for path in paths:
        header, execution = path[:1], path[:2]
        turn_credit = values[execution] - values[()]
        header_credit = values[header] - values[()]
        execution_credit = values[execution] - values[header]
        residual = values[path] - values[execution]
        assert header_credit + execution_credit == turn_credit
        assert turn_credit + residual == values[path] - values[()]
        if shape[0] == 1:
            assert header_credit == 0  # Fixed by design; true header value unknown.
        if shape[2] == 1:
            assert residual == 0  # Empirical identity, not zero downstream variance.


def expected_cross_product(p, q):
    total = 0
    for a1, b1, a2, b2 in product((0, 1), repeat=4):
        probability = 1
        for bit, rate in zip((a1, b1, a2, b2), (p, q, p, q)):
            probability *= rate if bit else 1 - rate
        total += probability * (a1 - b1) * (a2 - b2)
    return total


def main():
    for heads, executions, repeats in ((1, 2, 1), (1, 2, 2), (2, 2, 1), (2, 2, 2)):
        leaves = heads * executions * repeats
        for outcomes in product((Fraction(0), Fraction(1)), repeat=leaves):
            check_tree(outcomes, (heads, executions, repeats))
        print(f"{heads} x {executions} x {repeats}: {2**leaves} binary labelings passed")

    rates = [Fraction(i, 4) for i in range(5)]
    for p, q in product(rates, repeat=2):
        assert expected_cross_product(p, q) == (p - q) ** 2
    print("25 probability pairs: cross-product identity passed")


if __name__ == "__main__":
    main()
