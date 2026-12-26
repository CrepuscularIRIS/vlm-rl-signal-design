"""Raw positive evidence gain with a single simultaneous one-step transfer."""
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch

UNITS = {"G2": "option_probability", "G4": "mean_token_logp"}
FIELDS = ("caption", "box", "source")
from positive_evidence import allocate

BETA = 1.0
RHO = .25


def credit(data, mm, rows):
    cfg = os.environ
    check = json.loads((Path(__file__).resolve().parents[3]/'step1_parity.json').read_text())
    assert 0 <= check['max_abs_diff'] < .1 and check['histories'] == 29
    assert cfg['FW_VARIANT'] == 'positive_delay' and float(cfg['FW_RHO']) == .25
    assert cfg['FW_PLACEMENT'] == 'joint' and float(cfg['FW_STRENGTH']) == BETA
    assert cfg['CAPTION_SUCCESS_COST'] == '0'
    return apply_pairs(data, mm, rows, rho=float(cfg['FW_RHO']))


@torch.no_grad()
def apply_pairs(data, mm, rows, *, rho):
    adv = data.batch['advantages']
    mask = data.batch['response_mask'].bool()
    ids = data.batch['responses']
    assert adv.dtype == torch.float32 and rho == RHO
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
            assert r['gate'] == r['delta'] == 0 and r['raw_all'] == int(wins == 8)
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
            assert 2 <= n <= 5
            a = allocate(j['gold'], lengths, rho=rho, beta=BETA, normalize=False)
            total = math.fsum(a.gain)
            assert math.isclose(math.fsum(a.delayed), total, abs_tol=1e-12)
            t = r['fw'] = dict(gold=j['gold'], log_gold=j['log_gold'], lengths=lengths,
                               gain=a.gain, donated=a.donated, delayed=a.delayed,
                               actual_delta=[0.]*n, rounded_to_zero=[],
                               **{f+'_tokens':[len(w[f]) for w in j['masks']] for f in FIELDS})
            if total == 0:
                continue
            c['selected'] += 1
            c['positive_turns'] += sum(e>0 for e in a.gain)
            c['transfer_paths'] += int(any(a.donated))
            c['transfers'] += sum(d>0 for d in a.donated)
            c['transferred_mass'] += math.fsum(a.donated)
            c['target_mass'] += total
            for k,d in enumerate(a.per_token_d):
                if not d:
                    continue
                ix = spans[k]
                base = r['stock']
                value = adv.new_tensor(base+d).item()
                actual = value-base
                assert actual >= 0 and abs(actual-d) <= torch.finfo(adv.dtype).eps * max(1.,abs(value))
                if actual == 0:
                    c['rounded_requests'] += 1
                    c['rounded_mass'] += a.delayed[k]
                    t['rounded_to_zero'].append(k+1)
                    continue
                adv[i,ix] = value
                t['actual_delta'][k] = actual
                c['changed_tokens'] += len(ix)
                c['seq_l1'] += actual*len(ix)/r['policy_tokens']
                for f in FIELDS:
                    count = len(j['masks'][k][f])
                    c[f+'_tokens'] += count
                    c[f+'_l1'] += actual*count
            mass = math.fsum(a*b for a,b in zip(t['actual_delta'],lengths))
            assert abs(mass-total) < 4e-4
            c['mass'] += mass
    m = stats['mixed']
    assert not adv[~mask].any()
    return dict(method='positive_evidence',variant='positive_delay',normalize=False,b0=False,
                rho=rho,strength=BETA,gold_units=UNITS,placement='joint',groups_by_kind=dict(kinds),
                requested=requested,coverage=dict(coverage),by_group=dict(stats),eligible=m['eligible'],
                h_rows=m['selected'],h_seq_l1=m['seq_l1'],h_tokens=m['changed_tokens'],
                transfers=m['transfers'],transfer_paths=m['transfer_paths'],
                transferred_mass=m['transferred_mass'],target_mass=m['target_mass'],mass=m['mass'],
                rounded_requests=m['rounded_requests'],rounded_mass=m['rounded_mass'])
