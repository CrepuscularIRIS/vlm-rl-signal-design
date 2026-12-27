"""G0 adds the raw correctness advantage to delivered grounding JSON interiors."""
import json
import os
from bisect import bisect_left, bisect_right
from itertools import accumulate
from pathlib import Path

plain = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
rest = [x for x in range(256) if x not in plain]
BYTE = {chr(c): b for c, b in zip(plain + list(range(256, 256 + len(rest))), plain + rest)}


def grounding_span(pieces, parsed, offset):
    from accepted_grounding import locate
    return locate(pieces, parsed, offset, BYTE)


def add(row, mask, spans, stock):
    end = 0
    for a,b in spans:
        assert end <= a < b <= row.numel() and bool(mask[a:b].all())
        assert bool((row[a:b] == stock).all())
        row[a:b] += stock
        end = b


def actor_check(fn, loss, logp, old, adv, mask, config, rank, row_factor):
    """Compare actual PPO derivatives at identical current logits; no second model pass."""
    import torch
    assert config.loss_avg_mode == 'seq' and config.loss_type == 'default'
    valid = mask.bool()
    first = valid.long().argmax(1, keepdim=True)
    baseline = adv.gather(1, first)
    selected = valid & (adv != baseline)
    if not selected.any():
        return
    assert torch.equal(adv[selected], (2 * baseline.expand_as(adv))[selected])
    current = torch.autograd.grad(loss, logp, retain_graph=True)[0].detach()
    replay = logp.detach().requires_grad_()
    orig,_ = fn(old_log_probs=old.detach(), log_probs=replay, advantages=baseline.expand_as(adv),
                response_mask=mask, clip_ratio_low=config.clip_ratio_low, clip_ratio_high=config.clip_ratio_high,
                clip_ratio_dual=config.clip_ratio_dual, tau_positive=config.tau_positive, tau_negative=config.tau_negative,
                loss_type=config.loss_type, loss_avg_mode=config.loss_avg_mode)
    base = torch.autograd.grad(orig,replay)[0]
    diff = current-base
    assert torch.allclose(diff[selected],base[selected],rtol=2e-4,atol=1e-8)
    assert torch.allclose(diff[~selected],torch.zeros_like(diff[~selected]),rtol=0.,atol=1e-8)
    receipt = dict(rows=mask.shape[0], grounding=int(selected.sum()), nonzero=int(base[selected].count_nonzero()),
                   base_abs=float(base[selected].abs().sum()*row_factor),
                   extra_abs=float(diff[selected].abs().sum()*row_factor))
    with (Path(os.environ['SHADOW_EVIDENCE'])/f'g0_actor_rank{rank}.jsonl').open('a') as out:
        out.write(json.dumps(receipt)+'\n')
