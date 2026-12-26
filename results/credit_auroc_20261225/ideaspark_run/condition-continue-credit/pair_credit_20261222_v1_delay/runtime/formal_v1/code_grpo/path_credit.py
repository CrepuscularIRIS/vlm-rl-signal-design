"""Fixed positive credit for one candidate pair per successful mixed-group path."""
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch

UNITS = {"G2": "option_probability", "G4": "mean_token_logp"}
FIELDS = ("caption", "box", "source")
BANDS = {"G2": 0.06209738914294238, "G4": .01}
BETA = 1.0  # one token-advantage unit in total, before seq-mean


def candidates(p, kind):
    """Return zero-based indices of the second requests. Gate in probability space."""
    tau = BANDS[kind]
    if not 3 <= len(p) <= 6 or not all(0 <= x <= 1 for x in p):
        raise ValueError("invalid probability trace")
    return [j for j in range(1, len(p)-1)
            if abs(p[j]-p[j-1]) <= tau and p[j+1] > max(p[j-1], p[j])+tau]


def allocate(p, kind, lengths, rho):
    if rho not in (0., .25) or len(lengths)+1 != len(p) or min(lengths) <= 0:
        raise ValueError("invalid allocation")
    hits = candidates(p, kind)
    per_token = [0.] * len(lengths)
    if hits:
        j = hits[0]
        per_token[j-1] = BETA*rho / lengths[j-1]
        per_token[j] = BETA*(1-rho) / lengths[j]
    assert math.isclose(math.fsum(x*n for x,n in zip(per_token,lengths)), BETA*bool(hits))
    return hits, per_token


def credit(data, mm, rows):
    cfg = os.environ
    check = json.loads((Path(__file__).resolve().parents[3]/'step1_parity.json').read_text())
    assert 0 <= check['max_abs_diff'] < .1 and check['histories'] == 29
    assert cfg['FW_VARIANT'] == 'delay' and float(cfg['FW_RHO']) == .25
    assert cfg['FW_PLACEMENT'] == 'joint' and float(cfg['FW_STRENGTH']) == BETA
    assert cfg['CAPTION_SUCCESS_COST'] == '1'
    return apply_pairs(data, mm, rows, rho=float(cfg['FW_RHO']))


@torch.no_grad()
def apply_pairs(data, mm, rows, *, rho):
    adv = data.batch['advantages']
    mask = data.batch['response_mask'].bool()
    ids = data.batch['responses']
    assert adv.shape == mask.shape == ids.shape and len(rows) == len(mm) == len(adv)
    assert sorted(r['i'] for r in rows) == list(range(len(rows)))
    assert torch.isfinite(adv).all() and not adv[~mask].any()
    groups = defaultdict(list)
    stats = defaultdict(Counter)
    coverage, kinds = Counter(), Counter()
    requested = 0
    for r in rows:
        j = mm[r['i']]['joint']
        assert all(j[k] == r[k] for k in ('qid','Y','excluded'))
        r.update(kind=j['kind'], fw_status=j['status'])
        coverage[j['status']] += 1
        requested += j['logical']
        groups[r['uid']].append((r,j))

    for group in groups.values():
        assert len(group) == 8 and len({(r['qid'],j['kind']) for r,j in group}) == 1
        kind = group[0][1]['kind']
        assert kind in UNITS
        kinds[kind] += 1
        wins = sum(r['Y'] for r,j in group)
        name = {8:'all_correct', 0:'all_wrong'}.get(wins, 'mixed')
        c = stats[name]
        c['groups'] += 1
        for r,j in group:
            assert r['gate'] == r['raw_all'] == int(wins == 8)
            assert not r['delta'] or wins == 8
            eligible = name == 'mixed' and r['Y']==1 and not r['excluded'] and r['C'] >= 2
            if not eligible:
                assert j['status'] == 'baseline' and not j['logical']
                continue
            c['eligible'] += 1
            if j['status'] != 'ready':
                assert j['status'] in ('invalid_layout_or_answer','missing_gold')
                continue
            i, n = r['i'], r['C']
            assert n == len(j['masks']) and n+1 == len(j['gold']) == len(j['log_gold']) == j['logical']
            assert all(math.isfinite(l) and l <= 0 and math.isclose(math.exp(l),p,rel_tol=1e-12,abs_tol=1e-300)
                       for l,p in zip(j['log_gold'],j['gold']))
            assert r['policy_tokens'] > 0 and r['stock'] >= 0 and (adv[i,mask[i]] == r['stock']).all()
            prev, spans = 0, []
            for k,w in enumerate(j['masks']):
                ix = sorted(w['caption']+w['source']+w['box'])
                assert w['caption'] and w['box'] and bool(w['source']) == (k>0)
                assert len(ix) == len(set(ix)) and prev <= w['lo'] <= ix[0] <= ix[-1] < w['hi'] <= adv.shape[1]
                assert mask[i,w['lo']:w['hi']].all() and ids[i,ix].tolist() == w['ids']
                prev = w['hi']
                spans.append(ix)
            lengths = list(map(len, spans))
            hits, per_token = allocate(j['gold'],kind,lengths,rho)
            t = r['fw'] = dict(gold=j['gold'], log_gold=j['log_gold'], lengths=lengths,
                               second_turns=[x+1 for x in hits], actual_delta=[0.]*n,
                               **{f+'_tokens':[len(w[f]) for w in j['masks']] for f in FIELDS})
            if not hits:
                continue
            c['selected'] += 1
            c['candidates'] += len(hits)
            c['transfers'] += int(rho>0)
            for k,d in enumerate(per_token):
                if not d:
                    continue
                ix = spans[k]
                base = r['stock']
                value = adv.new_tensor(base+d).item()
                actual = value-base
                assert actual > 0 and abs(actual*len(ix)-d*len(ix)) < 2e-4
                adv[i,ix] = value
                t['actual_delta'][k] = actual
                c['changed_tokens'] += len(ix)
                c['seq_l1'] += actual*len(ix)/r['policy_tokens']
                for f in FIELDS:
                    count = len(j['masks'][k][f])
                    c[f+'_tokens'] += count
                    c[f+'_l1'] += actual*count
            mass = math.fsum(a*b for a,b in zip(t['actual_delta'],lengths))
            assert abs(mass-BETA) < 4e-4
            c['mass'] += mass
    m = stats['mixed']
    assert not adv[~mask].any()
    return dict(method='pair_credit',variant='delay' if rho else 'immediate',
                rho=rho,strength=BETA,gold_units=UNITS,placement='joint',groups_by_kind=dict(kinds),
                requested=requested,coverage=dict(coverage),by_group=dict(stats),eligible=m['eligible'],
                h_rows=m['selected'],h_seq_l1=m['seq_l1'],h_tokens=m['changed_tokens'],
                transfers=m['transfers'],mass=m['mass'])
