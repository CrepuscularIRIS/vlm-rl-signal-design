"""CPU on P-FR fresh A51 failures (one per G8). Does gold teacher-forcing belief L_gold at
already-sampled positions identify (a) answerability there (R 2/2 correct) and (b) harmful
continuation (some earlier position with R 2/2 correct)? Compare with group support m."""
import json, pathlib, random, collections
src = pathlib.Path(__file__).resolve().parent.parent / 'p_fr_20261207' / 'fresh_cutoff_A.jsonl'
def auroc(s, y):
    P = [a for a, b in zip(s, y) if b]; N = [a for a, b in zip(s, y) if not b]
    if not P or not N: return None
    return sum((p > n) + .5 * (p == n) for p in P for n in N) / (len(P) * len(N))
pts, trajs = [], []
for l in open(src):
    r = json.loads(l); J = r['J']; D = r['draws']
    def strict(arm, j):
        ys = [d['Y'] == 1 and d['legal'] for d in D if d['arm'] == arm and d['j'] == j]
        return len(ys) >= 2 and all(ys)
    earlier = []
    for js, p in r['positions'].items():
        j = int(js); L = p.get('L_gold')
        if L is None: continue
        pts.append(dict(uid=r['uid'], m=r['m'], j=j, J=J, L=L, R2=strict('R', j), C2=strict('C', j), last=(j == J)))
        if j < J: earlier.append((j, L, strict('R', j)))
    if not earlier: continue
    peak = max(earlier, key=lambda e: e[1])
    Ls = {j: L for j, L, _ in earlier}
    trajs.append(dict(uid=r['uid'], m=r['m'], J=J, bmax=peak[1], tstar=peak[0],
                      harmful=any(e[2] for e in earlier),
                      drop=peak[1] - Ls[max(Ls)], R_at_peak=peak[2]))
out = {}
y = [p['R2'] for p in pts]
out['answerability_point_level'] = dict(n=len(pts), pos=sum(y), auroc_L=auroc([p['L'] for p in pts], y),
                                        auroc_m=auroc([p['m'] for p in pts], y))
mixed = [p for p in pts if p['m'] >= 1]
out['answerability_mixed_points'] = dict(n=len(mixed), pos=sum(p['R2'] for p in mixed),
    auroc_L=auroc([p['L'] for p in mixed], [p['R2'] for p in mixed]), auroc_m=auroc([p['m'] for p in mixed], [p['R2'] for p in mixed]))
yt = [t['harmful'] for t in trajs]
out['harmful_traj_level'] = dict(n=len(trajs), pos=sum(yt), auroc_bmax=auroc([t['bmax'] for t in trajs], yt),
    auroc_m=auroc([t['m'] for t in trajs], yt), auroc_bmax_plus_m_rank=None,
    auroc_drop=auroc([t['drop'] for t in trajs], yt))
mt = [t for t in trajs if t['m'] >= 1]
out['harmful_mixed_traj'] = dict(n=len(mt), pos=sum(t['harmful'] for t in mt),
    auroc_bmax=auroc([t['bmax'] for t in mt], [t['harmful'] for t in mt]),
    auroc_m=auroc([t['m'] for t in mt], [t['harmful'] for t in mt]),
    auroc_drop=auroc([t['drop'] for t in mt], [t['harmful'] for t in mt]))
# R correct at the belief-peak position itself (would a "stop at peak" rule be right?)
out['R2_at_peak_mixed'] = dict(n=len(mt), hit=sum(t['R_at_peak'] for t in mt))
# belief quintiles (mixed points) vs R2 rate
Ls = sorted(p['L'] for p in mixed); cuts = [Ls[int(len(Ls) * k / 5)] for k in range(1, 5)]
qs = collections.defaultdict(list)
for p in mixed: qs[sum(p['L'] >= c for c in cuts)].append(p['R2'])
out['mixed_point_L_quintile_R2_rate'] = {f'Q{k+1}': [len(v), round(sum(v) / len(v), 3)] for k, v in sorted(qs.items())}
# family bootstrap CI for key AUROCs
rng = random.Random(0)
def boot(items, score, lab, B=2000):
    fam = collections.defaultdict(list)
    for it in items: fam[it['uid']].append(it)
    keys = list(fam); vals = []
    for _ in range(B):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in fam[k]]
        a = auroc([score(x) for x in s], [lab(x) for x in s])
        if a is not None: vals.append(a)
    vals.sort(); return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)]
out['ci95'] = {'answerability_mixed_L': boot(mixed, lambda x: x['L'], lambda x: x['R2']),
               'harmful_mixed_bmax': boot(mt, lambda x: x['bmax'], lambda x: x['harmful']),
               'harmful_mixed_m': boot(mt, lambda x: x['m'], lambda x: x['harmful'])}
json.dump(out, open(pathlib.Path(__file__).with_name('BELIEF_PEAK.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))

# Does belief add information beyond m? AUROC of bmax within m layers (pooled, layer-stratified pairs)
def strat_auroc(items, score, lab, layer):
    num = den = 0
    for L in {layer(x) for x in items}:
        s = [x for x in items if layer(x) == L]
        P = [score(x) for x in s if lab(x)]; N = [score(x) for x in s if not lab(x)]
        num += sum((p > n) + .5 * (p == n) for p in P for n in N); den += len(P) * len(N)
    return num / den if den else None
lay = lambda x: 0 if x['m'] == 0 else 1 if x['m'] <= 2 else 2 if x['m'] <= 5 else 3
extra = dict(harmful_bmax_within_m_layers=strat_auroc(mt, lambda x: x['bmax'], lambda x: x['harmful'], lay),
             answerability_L_within_m_layers=strat_auroc(mixed, lambda x: x['L'], lambda x: x['R2'], lay))
out.update(extra); json.dump(out, open(pathlib.Path(__file__).with_name('BELIEF_PEAK.json'), 'w'), indent=1)
print(extra)
