"""Toy world for terminal-conditioned return (TCR). Teaching setting, not project data.

Root action a in {good, bad}, pi(good)=p. Final history h_T has answer accuracy q_a.
R ~ Bern(q_a). Coefficient on d/dz (root logit): s(good)=1-p, s(bad)=-p.
True gradient = p(1-p)(q_good - q_bad).

Estimators (group G, leave-one-out baseline, unnormalized unless stated):
  GRPO  : s(a_i) (R_i  - mean_{j!=i} R_j)
  TCR-K : s(a_i) (Rt_i - mean_{j!=i} Rt_j),  Rt = mean of the original R and K resampled answers
  TCR-inf: Rt = q_a (exact conditional expectation)
"""
import numpy as np

G, N = 8, 400_000
rng = np.random.default_rng(0)


def run(p: float, qg: float, qb: float) -> None:
    true = p * (1 - p) * (qg - qb)
    a = rng.random((N, G)) < p
    q = np.where(a, qg, qb)
    s = np.where(a, 1 - p, -p)
    R = (rng.random((N, G)) < q).astype(float)
    all_right = R.all(axis=1)
    all_same = all_right | (~R.any(axis=1))

    def loo(y: np.ndarray) -> np.ndarray:
        return y - (y.sum(1, keepdims=True) - y) / (G - 1)

    print(f"p={p} q_good={qg} q_bad={qb}  true={true:.4f}  "
          f"P(all-right)={all_right.mean():.3f}  P(zero-adv group)={all_same.mean():.3f}")
    rows = {"GRPO": R}
    for K in (1, 4):
        extra = rng.binomial(K, q).astype(float)
        rows[f"TCR-K{K}"] = (R + extra) / (K + 1)
    rows["TCR-inf"] = q
    for name, y in rows.items():
        g = (s * loo(y)).mean(1)                     # group-mean estimator, unnormalized
        in_same = (g * all_same).mean()              # part of the mean carried by zero-adv groups
        sd = y.std(1)
        gn = np.where(sd > 0, (s * (y - y.mean(1, keepdims=True))).mean(1) / np.where(sd > 0, sd, 1), 0.0)
        print(f"  {name:8s} mean={g.mean():+.4f} var={g.var():.5f} "
              f"mean-from-zero-adv-groups={in_same:+.4f} | own-std-normalized: mean={gn.mean():+.4f} var={gn.var():.4f}")


if __name__ == "__main__":
    run(0.5, 0.9, 0.4)    # crop choice matters
    run(0.5, 0.95, 0.75)  # high accuracy: many all-right groups
    run(0.5, 0.9, 0.9)    # no signal: own-std normalization amplifies resampling noise
