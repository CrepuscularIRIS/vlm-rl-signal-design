"""Standalone SG-Hybrid K0/K1/K2 arithmetic checks. Run with python3 check.py."""
from math import exp, fsum, isclose, isfinite, log
from random import Random

BANDS = {"G2": 0.06209738914294238, "G4": 0.01}


def credit(phi, kind, k):
    """Supply G2 legal-option posteriors or G4 mean log probabilities."""
    if kind not in BANDS or k not in (0, 1, 2) or not 1 <= len(phi) <= 6:
        raise ValueError("Expected G2/G4, K0/K1/K2 and the root plus up to five calls")
    if not all(isfinite(x) and (0 <= x <= 1 if kind == "G2" else x <= 0) for x in phi):
        raise ValueError("Invalid input scale")
    g = phi if kind == "G2" else [exp(x) for x in phi]
    tau = BANDS[kind]
    n = len(g) - 1
    # Arrays use one-based turn numbers. Index zero is the root.
    s = [0.0] + [b - a for a, b in zip(phi, phi[1:])]
    debit = [0.0] * (n + 1)
    received = [0.0] * (n + 1)
    if k:
        for j in range(2, n + 1):
            u = g[j] - g[j - 1]
            w = g[j] - g[j - 2]
            if abs(g[j - 1] - g[j - 2]) > tau or u <= tau or w <= tau:
                continue
            debit[j] = s[j] * min(0.25 * w / u, 0.5)
            prior = g[j - 3:j] if j >= 3 else []
            split = (k == 2 and j >= 3 and max(prior) - min(prior) <= tau
                     and g[j] - g[j - 3] > tau)
            if split:
                received[j - 2] += debit[j] / 2
            received[j - 1] += debit[j] / 2 if split else debit[j]
    result = [s[t] - debit[t] + received[t] for t in range(1, n + 1)]
    return result, debit[1:], received[1:]


def check():
    for k, expected in enumerate(([0, 0, 0.6], [0, 0.15, 0.45], [0.075, 0.075, 0.45])):
        actual = credit([0.2, 0.2, 0.2, 0.8], "G2", k)[0]
        assert all(isclose(a, b) for a, b in zip(actual, expected)) and len(actual) == 3
    assert credit([0.8, 0.2, 0.2, 0.6], "G2", 1)[1][-1] > 0  # below peak
    assert credit([0.8, 0.2, 0.6], "G2", 1)[1] == [0, 0]  # sharp drop
    assert credit([0.2], "G2", 2)[0] == []
    assert credit([0.1, 0.1, 0.1], "G2", 2)[0] == [0, 0]
    short = credit([log(x) for x in (0.2, 0.2, 0.8)], "G4", 1)[0]
    assert isclose(short[0], log(4) / 4)
    rng = Random(51)
    for _ in range(1000):
        p = [rng.uniform(0.01, 0.99)]
        for _ in range(rng.randrange(6)):
            p.append(min(0.999, max(0.001, p[-1] + rng.choice([0, 0.01, -0.03, 0.3, -0.25]))))
        for kind, phi in (("G2", p), ("G4", [log(x) for x in p])):
            baseline, _, _ = credit(phi, kind, 0)
            a = credit(phi, kind, 1)
            b = credit(phi, kind, 2)
            assert a[1] == b[1]
            for result, debit, received in (a, b):
                assert isclose(fsum(debit), fsum(received), abs_tol=1e-12)
                assert isclose(fsum(result), phi[-1] - phi[0], abs_tol=1e-12)
                assert all(0 <= d <= max(0, s / 2) for d, s in zip(debit, baseline))
    print("PASS: examples and 1000 synthetic paths on both score scales")


if __name__ == "__main__":
    check()
