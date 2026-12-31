"""G2 uses a descending cache. G4 prefills each real answer and reuses its KV for Mask."""

import math
import torch
from depth_body import suffix


def axes(positions, start=0):
    row = torch.arange(start, start + positions.size(-1), device=positions.device)
    return torch.cat((row[None, None, :], positions), 0)


def queries(tok, target, cuts, cap, first_depth=0):
    result = []
    for j, n in enumerate(cuts, first_depth):
        pre, body, label = suffix(tok, j, target)
        if not body or not pre:
            raise ValueError("empty gold")
        # The final answer token is a label, never an input to its own logit.
        tokens = pre + (body[:-1] if label is None else [])
        if n + len(tokens) + 1 > cap:
            raise OverflowError("probe exceeds context")
        result.append((tokens, body, label))
    return result


def answer_logp(head, h, body, label):
    if label is not None:
        logits = head(h[0, -1:])[0, body].float()
        return logits.double().log_softmax(-1)[label]
    assert h.shape[1] >= len(body)
    ids = torch.tensor(body, device=h.device)
    # Bound full-vocabulary logits even on an unusually long short answer.
    chunks = []
    for part, labels in zip(h[0, -len(body) :].split(32), ids.split(32), strict=True):
        chunks.append(head(part).float().log_softmax(-1).gather(1, labels[:, None]))
    return torch.cat(chunks).mean()


@torch.inference_mode()
def replay(
    model,
    proc,
    ids,
    cuts,
    images,
    grid,
    probes,
    cache,
    stats,
    *,
    initial=None,
    first_depth=0,
    validate=False,
):
    from caption_contracts import positions_for_sequence, grid_list

    assert not model.training and cuts[-1] == len(ids)
    assert (
        len(cuts) == len(probes) == len(images) - first_depth == len(grid) - first_depth
    )
    assert all(a < b for a, b in zip([0] + cuts, cuts))
    device = next(model.parameters()).device
    ids = list(ids)
    features = cache(images)
    grid = grid_list(grid)
    assert features["image_grid_thw"].tolist() == grid
    pos = positions_for_sequence(proc, ids, grid, 3).unsqueeze(1).to(device)
    features = {k: v.to(device) for k, v in features.items()}
    x = torch.tensor([ids], device=device)
    short_answer = probes[0][2] is None
    assert all((p[2] is None) == short_answer for p in probes)
    kv = None
    if not short_answer:
        kv = model.model(
            input_ids=x, position_ids=axes(pos), **features, use_cache=True
        ).past_key_values
        stats["prefills"] += 1
        stats["prefill_tokens"] += len(ids)
    else:
        assert set(features) == {"image_grid_thw", "pixel_values"}
        assert len(features["pixel_values"]) == sum(math.prod(row) for row in grid)
    pending = []

    def branch(lo, tokens, ps, body, label):
        assert kv.get_seq_length() >= lo and ps.size(-1) == tokens.size(-1)
        kv.crop(lo)
        assert kv.get_seq_length() == lo
        h = model.model.language_model(
            input_ids=tokens,
            position_ids=axes(ps, lo),
            past_key_values=kv,
            use_cache=True,
        ).last_hidden_state
        stats["suffix_tokens"] += tokens.size(-1)
        return answer_logp(model.lm_head, h, body, label)

    for i in reversed(range(len(cuts))):
        j = first_depth + i
        if not j and initial is not None:
            continue
        n = cuts[i]
        tail, body, label = probes[i]
        t = torch.tensor([tail], device=device)
        ex = (
            pos[..., n - 1 : n]
            + torch.arange(1, len(tail) + 1, device=device)[None, None, :]
        )
        if short_answer:
            # Match the independent HF teacher-forced reference for EVERY G4
            # boundary. Logits stop before the last label. No past answer or
            # later crop is visible when predicting any reference token.
            full_ids = ids[:n] + tail + body[-1:]
            prefix_grid = grid[: j + 1]
            patches = sum(math.prod(row) for row in prefix_grid)
            pp = (
                positions_for_sequence(proc, full_ids, prefix_grid, 3)
                .unsqueeze(1)
                .to(device)
            )
            full = torch.tensor([full_ids], device=device)
            idx = torch.arange(
                len(full_ids) - len(body) - 1, len(full_ids) - 1, device=device
            )
            result = model(
                input_ids=full,
                attention_mask=torch.ones_like(full),
                position_ids=pp,
                use_cache=bool(j),
                logits_to_keep=idx,
                image_grid_thw=features["image_grid_thw"][: j + 1],
                pixel_values=features["pixel_values"][:patches],
            )
            logits = result.logits[0].float()
            assert logits.size(0) == len(body)
            real = (
                logits.log_softmax(-1)
                .gather(1, torch.tensor(body, device=device)[:, None])
                .mean()
            )
            kv = result.past_key_values
            del result, logits
            stats["prefills"] += 1
            stats["g4_full_real"] += 1
            stats["prefill_tokens"] += len(full_ids)
        else:
            real = branch(n, t, ex, body, label)
        pending.append(("real", i, real))
        stats["real_reads"] += 1
        if j:
            hi = n - ids[:n][::-1].index(proc.image_token_id)
            lo = hi - math.prod(grid[j]) // 4
            assert lo > (cuts[i - 1] if i else 0) and hi < n
            assert ids[lo:hi] == [proc.image_token_id] * (hi - lo)
            assert (
                ids[lo - 1] == model.config.vision_start_token_id
                and ids[hi] == model.config.vision_end_token_id
            )
            m = branch(
                lo,
                torch.cat([x[:, hi:n], t], 1),
                torch.cat([pos[..., hi:n], ex], -1),
                body,
                label,
            )
            pending.append(("mask", i, m))
            stats["mask_reads"] += 1
            if validate:
                # Only for independent preflight on a complete, single boundary.
                assert len(cuts) == 1
                full = torch.cat([x, t], 1)
                attention = torch.ones_like(full)
                attention[:, lo:hi] = 0
                pp = (
                    positions_for_sequence(proc, ids + tail, grid, 3)
                    .unsqueeze(1)
                    .to(device)
                )
                assert torch.equal(pp, torch.cat((pos, ex), -1))
                h = model.model(
                    input_ids=full,
                    attention_mask=attention,
                    position_ids=axes(pp),
                    **features,
                    use_cache=False,
                ).last_hidden_state
                pending.append(("dense", i, answer_logp(model.lm_head, h, body, label)))
        if short_answer:
            kv = None
    # Only one device synchronization for all real + masked answer scores.
    values = torch.stack([v.double() for _, _, v in pending]).tolist()
    result = {
        "real": [initial] * len(cuts),
        "mask": [None] * len(cuts),
        "dense": [None] * len(cuts),
    }
    for (k, i, _), v in zip(pending, values, strict=True):
        if not math.isfinite(v) or v > 0:
            raise FloatingPointError((k, i, v))
        result[k][i] = v
    return result


def probe_boundary(proc, images, r, target, cache, stats, *, validate=False):
    import body_reader

    cuts = [len(r["ids"])]
    probes = queries(proc.tokenizer, target, cuts, r["cap"], first_depth=r["depth"])
    scores = replay(
        body_reader._MODEL,
        proc,
        r["ids"],
        cuts,
        images,
        r["grid"],
        probes,
        cache,
        stats,
        first_depth=r["depth"],
        validate=validate,
    )
    return {key: values[0] for key, values in scores.items()}
