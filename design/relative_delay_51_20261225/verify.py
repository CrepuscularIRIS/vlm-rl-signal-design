"""Run python verify.py with Python 3 and NumPy. No model, network or training."""
from pathlib import Path
from csv import DictReader
import json
import numpy as np

root = Path(__file__).resolve().parent
with (root / "panel.csv").open() as f:
    rows = list(DictReader(f))
with (root / "historical_auc.csv").open() as f:
    reference = {(r["tag"], r["label"], r["score"]): r for r in DictReader(f)}
assert (len(rows), len({x["family"] for x in rows}), len({x["proposal"] for x in rows})) == (235,28,172)


def auc(z, y, w):
    a, b = w[:, y], w[:, ~y]
    diff = z[y, None] - z[None, ~y]
    total = a.sum(1) * b.sum(1)
    wins = ((a @ ((diff > 0) + 0.5*(diff == 0))) * b).sum(1)
    return np.divide(wins,total,out=np.full(len(w),np.nan),where=total>0)


def ci(s):
    return np.r_[s[0],np.nanpercentile(s[1:],[2.5,97.5])]


def summarize(tag):
    r = [x for x in rows if x["tag"]==tag]
    def col(k):
        return np.array([float(x[k]) for x in r])
    fam = list(dict.fromkeys(x["family"] for x in r))
    n = len(fam)
    idx = [fam.index(x["family"]) for x in r]
    counts = np.random.default_rng(20261225).multinomial(n,np.ones(n)/n,2000)
    w = np.vstack([np.ones(n),counts])[:,idx]
    g, b, a = col("real"), col("gb"), col("now")
    def value(control):
        return np.maximum(0, g-np.maximum(a,control))
    v = value(b)
    scores = dict(gain=np.maximum(0,g-a),V1=value(col("random_1")),
                  V3=value(np.mean([col("random_"+str(i)) for i in (1,2,3)],axis=0)),
                  v_blur=v,weight=np.minimum(1,v/.07))
    for label,y in [("rise",col("R")>col("U")), ("guide",col("L")>0)]:
        print(tag,label,"positive/total",y.sum(),len(y),"families",n)
        stats = {k:auc(s,y,w) for k,s in scores.items()}
        for k,s in stats.items():
            if (tag,label,k) in reference:
                ref = reference[tag,label,k]
                np.testing.assert_allclose(ci(s),[float(ref[f]) for f in ("auc","lo","hi")],atol=1e-10,rtol=0)
            print(" ",k,np.round(ci(s),4))
        for name in ["V3","gain"]:
            print("  v_blur minus",name,np.round(ci(stats["v_blur"]-stats[name]),4))


for tag in ("da51","db51","ia51","ib51"):
    summarize(tag)
for field in ("ld_seconds","random1_seconds","random3_seconds"):
    print(field,np.mean([float(x[field]) for x in rows]))
data=json.loads((root/"first_step.json").read_text())
log=data["online_readers"]
assert {(r["rank"],r["block"]) for r in log}=={(i,j) for i in range(4) for j in range(4)} and len(log)==16
for k in ("logical","requests","ld_requests","ld_physical","skipped","ld_fallback","ld_seconds"):
    print(k,sum(r[k] for r in log))


def time_sum(key=None):
    return sum(max(r["elapsed_s"]-(r[key] if key else 0)
                   for r in log if r["block"]==i) for i in range(4))


print("reader proxy, LD change, short HD change",time_sum(),time_sum()-time_sum("ld_seconds"),time_sum()-time_sum("body_seconds"))
step=data["online_step1"]
m=step["by_group"]["mixed"]
assert m["selected"]==sum(x["ld_requests"] for x in log)==345
assert m["actual_transfers"]==m["success_changed"]+m["failure_changed"]==250
assert m["rounded_requests"]==2 and m["supported"]==251
for side in ("success","failure"):
    print(side,m[side+"_sum_relative"]/m[side+"_changed_actions"],m[side+"_sum_response_ratio"]/m[side+"_changed"])
print("front share",m["front_mass"]/m["mass"])
print("batch mean absolute advantage increment",m["seq_l1"]/(8*step["groups"]))
