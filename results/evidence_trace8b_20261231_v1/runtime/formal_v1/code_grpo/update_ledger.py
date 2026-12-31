"""Per-step update ledger (10-28, user: prove which pool questions were trained on and that groups carry signal).

Driver-side wrapper of ray_trainer.compute_advantage (runs on the final batch of each step, after DAPO filtering):
appends one JSON line per step to CAPTION_UPDATE_LOG with
- qids: stable pool question ids (dataset `uid` column) of the groups entering the update;
- groups: all_correct / all_wrong / mixed counts over the step's groups (by correctness of each rollout);
- adv: share of response tokens with non-zero advantage, and mean |advantage| over response tokens.
Generation-time coverage (incl. DAPO-filtered groups) stays in CAPTION_ROLLOUT_LOG (field `qid`).
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

_STEP = int(__import__('os').environ.get('SC_RESUMED_STEP','0'))


def step_record(qids, uids, correct, adv, mask) -> dict:
    """Pure summary of one update batch (CPU-testable)."""
    groups = defaultdict(list)
    for u, c in zip(uids, correct):
        groups[u].append(c)
    kinds = {"all_correct": 0, "all_wrong": 0, "mixed": 0}
    for v in groups.values():
        kinds["all_correct" if min(v) >= 1 else "all_wrong" if max(v) <= 0 else "mixed"] += 1
    m = mask.bool()
    n_tok = int(m.sum())
    nz = int(((adv != 0) & m).sum())
    return {"n_traj": len(uids), "n_groups": len(groups), "qids": sorted(set(qids)), "groups": kinds,
            "adv_nonzero_token_share": nz / max(1, n_tok), "adv_abs_mean": float(adv.abs()[m].mean()) if n_tok else 0.0}


def install() -> None:
    path = os.environ.get("CAPTION_UPDATE_LOG")
    bbox_cfg = None
    if os.getenv("CAPTION_BBOX_CREDIT") == "1":
        from bbox_credit import settings as bbox_settings
        bbox_cfg = bbox_settings()
    if not path and not bbox_cfg:
        return
    import verl.trainer.ray_trainer as RT
    if getattr(RT.compute_advantage, "_ledger", False):
        return
    original = RT.compute_advantage

    def compute_advantage(data, *args, **kwargs):
        global _STEP
        mm = data.non_tensor_batch["multi_modal_data"]
        excluded = [m.get("caption_excluded", False) for m in mm]
        if os.getenv("CAPTION_EXCLUDE_GROUP_STATS") == "1" and any(excluded):
            from collections import Counter
            import torch

            uids = data.non_tensor_batch["uid"]
            counts = Counter(uid for uid, skip in zip(uids, excluded) if not skip)
            keep = [i for i, (uid, skip) in enumerate(zip(uids, excluded)) if not skip and counts[uid] > 1]
            mask = data.batch["response_mask"]
            for key in ("advantages", "returns"):
                data.batch[key] = torch.zeros_like(mask, dtype=torch.float32)
            if keep:
                selected = original(data[keep], *args, **kwargs)
                for key in ("advantages", "returns"):
                    data.batch[key][keep] = selected.batch[key]
        else:
            data = original(data, *args, **kwargs)
        rewards = data.batch["token_level_rewards"].sum(-1)
        scores = rewards.tolist()
        from success_cost import apply
        apply(data,mm,scores,_STEP+1)
        pbrs = os.getenv("CAPTION_PBRS_QS") == "1"
        if pbrs:
            from pbrs_qs import apply_credit, settings
            from pbrs_delta import compute_v7, tool_settings
            from caption_contracts import _log_rollouts
            _, coefficient, draw_count = settings()
            beta, sigma_tool = tool_settings()
            spans = [m["caption_turn_spans"] for m in mm]
            probes = [m["caption_pbrs"] for m in mm]
            if coefficient and any(not draws or draws[0]["draws"] or
                                   any(len(turn["draws"]) != draw_count for turn in draws[1:]) for draws in probes):
                raise ValueError("PBRS probe count disagrees with rollout boundaries")
            q = [[sum(turn["draws"])/len(turn["draws"]) if turn["draws"] else 0. for turn in row] for row in probes]
            mask = data.batch["response_mask"]
            v7 = None
            if beta:
                actions = [m["caption_turn_crops"] for m in mm]
                cropped = [[event is not None for event in row] for row in actions]
                adv, v7 = compute_v7(data.batch["advantages"], rewards, data.non_tensor_batch["uid"],
                                     excluded, q, spans, cropped, mask, coefficient, beta, sigma_tool)
                credit = [[turn["A"] for turn in row] for row in v7]
            else:
                adv, credit = apply_credit(data.batch["advantages"], rewards, data.non_tensor_batch["uid"],
                                           excluded, q, spans, mask, coefficient)
            data.batch["advantages"] = data.batch["returns"] = adv
            for row, values, meta in zip(credit or [[] for _ in mm], q, mm, strict=True):
                meta["caption_turn_advantages"] = row
                meta["caption_qs"] = values
            if v7 is not None:
                for row, meta in zip(v7, mm, strict=True):
                    meta["caption_v7"] = row
            _log_rollouts(data, mm, scores, mask)
        from gamma_pbrs import DRAWS, GAMMA, all_turn_probes_enabled, advantages, validate_settings
        from tcr_pbrs import enabled as tcr_enabled
        all_turn_probes = all_turn_probes_enabled()
        if all_turn_probes:
            from caption_contracts import _log_rollouts
            from present import proto

            tcr = tcr_enabled()
            if tcr:
                from tcr_pbrs import advantages
            validate_settings(1. if tcr else GAMMA)
            spans = [m["caption_turn_spans"] for m in mm]
            probes = [m["caption_pbrs"] for m in mm]
            draws = [[turn["draws"] for turn in row] for row in probes]
            if any(len(ds) != DRAWS or any(x not in (0, 1) for x in ds)
                   for row in draws for ds in row):
                raise ValueError("Turn credit must record four binary probe results per observed turn")
            cropped = [[action is not None for action in m["caption_turn_crops"]] for m in mm]
            if any(sum(row) != m["caption_crops"] for row, m in zip(cropped, mm, strict=True)):
                raise ValueError("Executed crop count disagrees with turn ledger")
            words = [[proto.parse_step(t).get("behavior") for t in m["caption_audit_turns"]] for m in mm]
            terminals = [m["caption_terminal"] for m in mm]
            mask = data.batch["response_mask"]
            adv, turn_rows = advantages(data.batch["advantages"], mask, spans, scores,
                data.non_tensor_batch["uid"], excluded, cropped, draws, words, terminals)
            data.batch["advantages"] = data.batch["returns"] = adv
            for row, meta in zip(turn_rows, mm, strict=True):
                meta["caption_all_turn_credit"] = row
            _log_rollouts(data, mm, scores, mask)
        if os.getenv("CAPTION_TREE_CREDIT") == "1":
            assert not (pbrs or all_turn_probes or bbox_cfg or os.getenv("CAPTION_PAIRED_CONTINUE")=="1")
            from tree_credit import apply_live as apply_tree_live
            apply_tree_live(data, mm, scores, excluded)
        if os.getenv("CAPTION_PAIRED_CONTINUE") == "1":
            assert not (pbrs or all_turn_probes or bbox_cfg)
            from paired_live import apply_live
            apply_live(data, mm, scores, excluded)
        bbox_stats = None
        if bbox_cfg:
            if pbrs or all_turn_probes:
                raise ValueError("B4 local advantage is a standalone credit arm")
            from bbox_credit import apply_batch as apply_bbox_credit
            bbox_stats = apply_bbox_credit(data, bbox_cfg)
        audit_path = os.environ.get("CAPTION_FIRST_BATCH_PATH")
        if _STEP == 0 and audit_path:
            import torch
            torch.save(dict(
                uids=[str(u) for u in data.non_tensor_batch["uid"]],
                qids=[m.get("caption_qid", "") for m in mm],
                excluded=excluded,
                rewards=data.batch["token_level_rewards"].sum(-1).cpu(),
                advantages=data.batch["advantages"].cpu(),
                mask=data.batch["response_mask"].bool().cpu(),
                attention=data.batch["attention_mask"][:, -data.batch["response_mask"].shape[1]:].bool().cpu(),
                receipt_spans=[m.get("caption_receipt_spans", []) for m in mm],
                **(dict(draws=draws, cropped=cropped, words=words, terminals=terminals,
                        **({"tcr_rows": turn_rows} if tcr else {"gamma_rows": turn_rows}),
                        turn_spans=spans, turns=[m["caption_audit_turns"] for m in mm])
                   if all_turn_probes else {}),
                **(dict(probes=probes, q=q, turn_spans=spans, credit=credit)
                   if pbrs else {}),
                **(dict(cropped=cropped, actions=actions, v7=v7,
                        beta=beta, sigma_tool=sigma_tool) if pbrs and beta else {}),
            ), audit_path)
        rec = step_record([m.get("caption_qid", "") for m in mm], list(data.non_tensor_batch["uid"]),
                          [1.0 if s > 0 else 0.0 for s in scores], data.batch["advantages"], data.batch["response_mask"])
        if pbrs:
            sign_credit = [sum(max(0., sign*val)*(end-start)
                           for row,m in zip(credit or [],mm)
                           for val,(start,end,_) in zip(row,m["caption_turn_spans"],strict=True))
                           for sign in (1.,-1.)]
            rec.update(token_credit_positive=sign_credit[0],token_credit_negative=sign_credit[1])
        if bbox_stats is not None:
            rec["bbox_credit"] = bbox_stats
        _STEP += 1
        rec = {"call": _STEP, **rec}
        if path:
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        print(f"[ledger] call={_STEP} groups={rec['n_groups']} {rec['groups']} "
              f"adv_nonzero_tok={rec['adv_nonzero_token_share']:.3f} adv_abs={rec['adv_abs_mean']:.4f}", flush=True)
        return data

    compute_advantage._ledger = True
    RT.compute_advantage = compute_advantage


def install_optimizer_probe() -> None:
    """Record the first optimizer call at each LR on each rank during smoke."""
    from pathlib import Path
    import torch
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    original = DataParallelPPOActor._optimizer_step

    def step(self):
        lr = float(self.actor_optimizer.param_groups[0]["lr"])
        seen = getattr(self, "_caption_probe_lrs", set())
        if lr in seen:
            return original(self)
        candidates = []
        for group in self.actor_optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                flat = parameter.detach().reshape(-1)
                if flat.numel():
                    view = flat[:4096]
                    candidates.append((view, view.clone()))
                if len(candidates) == 8:
                    break
            if len(candidates) == 8:
                break
        norm = original(self)
        delta = max((float((view - before).abs().max()) for view, before in candidates), default=0.0)
        if lr == 0 or delta > 0:
            seen.add(lr)
            self._caption_probe_lrs = seen
        rank = torch.distributed.get_rank()
        path = Path(os.environ["CAPTION_UPDATE_PROBE_DIR"]) / f"rank{rank}.jsonl"
        with path.open("a") as out:
            out.write(json.dumps(dict(rank=rank, lr=lr, parameter_delta=delta,
                                      probes=len(candidates), grad_norm=float(norm))) + "\n")
        return norm

    DataParallelPPOActor._optimizer_step = step


if __name__ == "__main__":
    import torch
    r = step_record(["a", "a", "b", "b"], ["u1", "u1", "u2", "u2"], [1.0, 0.0, 1.0, 1.0],
                    torch.tensor([[0.5, 0.5, 0.0], [-0.5, -0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                    torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]]))
    assert r["groups"] == {"all_correct": 1, "all_wrong": 0, "mixed": 1} and r["qids"] == ["a", "b"]
    assert r["adv_nonzero_token_share"] == 0.5 and abs(r["adv_abs_mean"] - 0.25) < 1e-9
    print("update_ledger ok", r)
