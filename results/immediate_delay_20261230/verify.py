"""CPU replay from anonymous scores. Run with Python 3 and NumPy."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

def load(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))

def col(rows, key):
    a = np.array([float(r[key]) for r in rows])
    assert np.isfinite(a).all()
    return a

def immediate(prev, real, masked):
    return np.maximum(0, real - np.maximum(prev, masked))

def trace(lp_before, lp_after):
    return np.log(.1-lp_before) - np.log(.1-lp_after)

def area(y, x, group=None):
    i, j = np.where(y[:,None] & ~y[None,:])
    wins = (x[i]>x[j]) + .5*(x[i]==x[j])
    if group is None:
        return wins.mean()
    _, g = np.unique(group, return_inverse=True)
    n = int(g.max()) + 1
    rng = np.random.default_rng(20261230)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n,1/n), size=5000)])
    def count(v):
        mat = np.bincount(g[i]*n+g[j], weights=v, minlength=n*n).reshape(n,n)
        return ((w@mat)*w).sum(1)
    return count(wins)/count(np.ones_like(wins))

def show(name, x):
    lo, hi = np.quantile(x[1:], [.025,.975])
    print(f"{name:22s} {x[0]:.3f} [{lo:.3f}, {hi:.3f}]")

def main():
    a = load("immediate.csv")
    assert len(a)==579 and len(set(col(a,"family")))==28
    for key, n, expected in [('I',119,.606),('D',116,.736),('S',172,.637),('R',172,.629)]:
        t = [r for r in a if r['reader']==key]
        assert len(t)==n
        v = immediate(*(col(t,k) for k in ('now','real','fast')))
        score = area(col(t,'y')>0, v)
        assert round(score,3)==expected
        print(f"Immediate {key} n={n} {score:.3f}")
    ms, ref = (col(a,k).sum() for k in ('fast_ms','fast_rand_ms'))
    print(f"Additional scoring {ms/1000:.2f}s vs {ref/1000:.2f}s, saved {1-ms/ref:.1%}")
    a = load("delay.csv")
    def x(k):
        return col(a,k)
    fam = x("family")
    assert len(a)==182 and len(set(fam))==37
    real, swap = (np.stack([x(side+str(i)) for i in range(1,5)]).mean(0) for side in ('real','swap'))
    y = real > swap
    assert y.sum()==121 and (real<swap).sum()==61
    print(f"Gold: real {real.mean():.4f}, swap {swap.mean():.4f}")
    values = {
        'raw next': x('g2')-x('g1'),
        'masked next': immediate(x('g1'),x('g2'),x('m2')),
        'G8 preference shift': x('S'),
        'G8 mean': x('mean_U')-x('gold_now'),
        'standardized': x('stdU')-x('gold_now'),
        'TRACE': trace(x('lp_now'),x('lp_std')),
    }
    stats = {}
    for (key, v), expected in zip(values.items(), [.613,.643,.414,.741,.745,.750]):
        stats[key] = area(y,v,fam)
        show(key,stats[key])
        assert round(stats[key][0],3)==expected
        print("  natural SFT / B16",*(f"{area(x(k)>0,v):.3f}" for k in ('sft_free','actor_free')))
    for name in ('TRACE','G8 mean'):
        show(name+' vs standardized', stats[name]-stats['standardized'])
    i,j = np.where(y[:,None] & ~y[None,:])
    keep = (fam[i]==fam[j]) & (x('k')[i]==x('k')[j])
    v = values['TRACE']
    diff = (v[i]-v[j])[keep]
    assert len(diff)==65 and len(set(fam[i[keep]]))==20
    print(f"TRACE within question and turn {((diff>0)+.5*(diff==0)).mean():.3f} ({len(diff)} pairs)")

if __name__ == '__main__':
    main()
