"""SG-NS scalar checks. Python 3.10+, standard library. No model or network."""
import hashlib
import json
import math
import random
import struct
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path

BANDS = {"G2": 0.06209738914294238, "G4": 0.01}
EPS = 1e-6


def windows(g, tau, mode):
    """g[0] is the root. Array index j is paper turn t=j+1."""
    assert mode in {"peak", "no_peak", "add", "none"}
    assert g and all(0 <= x <= 1 for x in g)
    s = [y - x for x, y in zip(g, g[1:])]
    d = [0.0] * len(s)
    for j in range(len(s) - 1):
        w = g[j + 2] - g[j]
        if mode == "none" or abs(s[j]) > tau or w <= tau:
            continue
        old = g[j + 2] - max(g[:j + 2])
        u = old if mode == "peak" or (mode == "add" and old > tau) else s[j + 1]
        if u > tau:
            d[j] = min(0.25 * w, 0.5 * u)
    r = [x + d[j] - (d[j - 1] if j else 0) for j, x in enumerate(s)]
    assert abs(math.fsum(r) - (g[-1] - g[0])) < 1e-12
    return d, r


def process(paths, tau, mode="no_peak", floor=True, cap=False):
    """One question. Supply only paths eligible for scoring. Returns kappa before lambda."""
    rows = [windows(g, tau, mode)[1] for g in paths]
    pool = [x for row in rows for x in row]
    if not pool:
        return rows
    mu = math.fsum(pool) / len(pool)
    sd = math.sqrt(math.fsum((x - mu) ** 2 for x in pool) / len(pool))

    def z(x, use_floor):
        if len(pool) < 2 or sd == 0 or abs(x - mu) <= 4 * math.ulp(1.0):
            return 0.0
        v = (x - mu) / (max(sd, tau if use_floor else 0.0) + EPS)
        return min(5.0, max(-5.0, v))

    out = []
    for row in rows:
        denom = max(1.0, math.fsum(abs(z(x, False)) for x in row)) if cap else 1.0
        out.append([z(x, floor) / denom for x in row])
    return out


def log_windows(g, log_g, tau):
    """Log-N. In production, retain log_g from the scoring forward pass."""
    assert len(g) == len(log_g) and all(math.isfinite(x) for x in log_g)
    shares, _ = windows(g, tau, "no_peak")
    ds = [b - a for a, b in zip(log_g, log_g[1:])]
    transfer = [0.0] * len(ds)
    for j, d in enumerate(shares):
        if d > 0:
            frac = d / (g[j + 2] - g[j + 1])
            assert 0 < frac <= 0.5
            transfer[j] = frac * ds[j + 1]
    r = [x + transfer[j] - (transfer[j-1] if j else 0) for j, x in enumerate(ds)]
    assert math.isclose(math.fsum(r), log_g[-1]-log_g[0], abs_tol=1e-12)
    return r


def examples():
    tau = BANDS["G2"]
    for a, b, value in [(.01, .02, .6931), (.5, .51, .0198), (.5, .7, .3365)]:
        assert round(math.log(b)-math.log(a), 4) == value
    g = [[.8, .2, .21, .6]] + [[.8, .8]] * 7
    assert process([[.5], [.5, .6]], tau) == [[], [0.0]]
    assert process([[.5, .6]] * 8, tau) == [[0.0]] * 8
    assert windows([.4, .25, .8], tau, "no_peak")[0] == [0, 0]
    assert windows([.5, .5, .625], .125, "no_peak")[0] == [0, 0]
    assert windows([.5, .375, .75], .125, "no_peak")[0][0] == .0625
    assert windows([.5, .5, .75], .125, "no_peak")[0][0] == .0625
    assert windows([.5, .375, .625], .125, "no_peak")[0][0] == 0
    assert windows(g[0], tau, "peak")[0] == [0, 0, 0]
    assert abs(windows(g[0], tau, "no_peak")[0][1] - .1) < 1e-12
    assert [round(x, 3) for x in process(g, tau, "peak", False)[0]] == [-2.573, .133, 1.819]
    q = process(g, tau)[0]
    b = -.5 / (math.sqrt(2 / 7) + EPS)
    assert [round(x + b, 3) for x in q] == [-3.663, -.324, .522]
    assert [round(x, 3) for x in process(g, tau, cap=True)[0]] == [-.569, .127, .304]
    tiny = [[.5, .501], [.5, .499]] * 4
    assert round(process(tiny, tau)[0][0], 4) == .0161
    assert round(process(tiny, tau, floor=False)[0][0], 3) == .999
    # One outlier in 40 calls, with the unregularized z clipped to 5.
    tail = [[.5] * 6 for _ in range(8)]
    tail[0][-1] = .6
    assert process(tail, tau, floor=False)[0][-1] == 5
    assert 1 < process(tail, tau)[0][-1] < 2
    rng = random.Random(42)
    for _ in range(1000):
        paths = [[rng.random() for _ in range(rng.randint(1, 6))] for _ in range(8)]
        tau = rng.choice(list(BANDS.values()))
        for row in paths:
            log_windows(row, list(map(math.log, row)), tau)
        for mode in ("peak", "no_peak", "add", "none"):
            normal = process(paths, tau, mode, False)
            small = process(paths, tau, mode)
            capped = process(paths, tau, mode, cap=True)
            for a, b, c in zip(normal, small, capped):
                assert sum(map(abs, c)) <= 1 + 1e-12
                assert all(abs(x) >= abs(y) >= abs(z) and x*y >= 0 for x, y, z in zip(a, b, c))
    print("Examples and 1000 synthetic groups OK")


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def archive(directory):
    """Optional. Requires the two original SG51 logs, never distributed by this script."""
    root = Path(__file__).resolve().parents[2]
    hashes = json.loads((root / "results/signed_gold_51_20261219/data/training_sha256.json").read_text())["SG"]
    steps, rows = [directory / name for name in ("cost_steps.jsonl", "cost_rollouts.jsonl")]
    for file in (steps, rows):
        with file.open("rb") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)
            assert h.hexdigest() == hashes[file.name]
    assert all(json.loads(line)["bands"] == BANDS for line in steps.read_text().splitlines())
    c = Counter()
    with rows.open() as stream:
        for _, group in groupby(map(json.loads, stream), key=lambda x: (x["step"], x["qid"])):
            all_rows = list(group)
            assert len(all_rows) == 8
            c["rows"] += 8
            xs = [x for x in all_rows if x.get("fw")]
            if not xs:
                continue
            assert len({x["kind"] for x in xs}) == 1
            tau = BANDS[xs[0]["kind"]]
            ys = sum(x["Y"] for x in all_rows)
            pool_max = max(abs(v) for x in xs for v in x["fw"]["r"])
            baseline = process([x["fw"]["gold"] for x in xs], tau, "peak", False)
            for x, zs in zip(xs, baseline):
                f = x["fw"]
                g, base, logged = f["gold"], f["base"], f["actual_delta"]
                d, r = windows(g, tau, "peak")
                dn, _ = windows(g, tau, "no_peak")
                assert d == f["share"] and r == f["r"]
                assert len(logged) == len(zs) == x["C"]
                assert all(f32(base + z) == base + v for z, v in zip(zs, logged))
                c["paths"] += 1
                c["calls"] += len(r)
                c["pairs"] += len(r) - 1
                c["low_sigma_calls"] += len(r) * (f["sigma"] < tau)
                c["above_one_paths"] += sum(map(abs, logged)) > 1
                if 0 < ys < 8 and abs(base) >= 1:
                    c["mixed_large_base_flips"] += sum(base*(base+v) < 0 for v in logged)
                if pool_max <= tau:
                    c["small_group_calls"] += len(r)
                    c["small_group_large_updates"] += sum(abs(v) >= 1 for v in logged)
                for j, (a, b) in enumerate(zip(d, dn)):
                    assert b >= a
                    c["old"] += a > 0
                    c["new"] += b > 0
                    c["raised"] += 0 < a < b
                    if a == 0 and b > 0:
                        c["added"] += 1
                        c["below_peak"] += g[j+2] < max(g[:j+2])
                        c["correct"] += int(x["Y"])
                        c[x["kind"]] += 1
    print(json.dumps(c, sort_keys=True, indent=2))
    assert dict(c) == json.loads(Path(__file__).with_name("counts.json").read_text())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep checks active.")
    examples()
    if len(sys.argv) == 2:
        archive(Path(sys.argv[1]))
