"""B4 local bbox credit for Caption v5.1 GRPO.

The outcome reward stays Y. Only selected, actually sampled action tokens receive
a local advantage increment. This is not a PBRS telescoping reward.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import random

GROUNDING = re.compile(r"<grounding>.*?</grounding>", re.S)
THINK = re.compile(r"<think>.*?</think>", re.S)
NUMBER = r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?"
BBOX = re.compile(r'"bbox_2d"\s*:\s*\[\s*' + r"\s*,\s*".join(
    "(" + NUMBER + ")" for _ in range(4)) + r"\s*\]")
MASKS = ("turn", "grounding", "coord_box")
DOSE_SCOPES = (*MASKS, "wrong", "trajectory")
MODES = ("additive", "sign_preserving")


def settings():
    if os.getenv("CAPTION_BBOX_CREDIT", "0") != "1":
        return None
    mode = os.getenv("CAPTION_BBOX_CREDIT_MODE", "additive")
    scope = os.getenv("CAPTION_BBOX_CREDIT_MASK", "coord_box")
    coefficient = float(os.environ["CAPTION_BBOX_CREDIT_LAMBDA"])
    sread = float(os.getenv("CAPTION_BBOX_CREDIT_SREAD", "24"))
    dose_match = os.getenv("CAPTION_BBOX_CREDIT_DOSE_MATCH", "0") == "1"
    if dose_match and mode != "sign_preserving":
        raise ValueError("Matched-dose B4 is the standalone sign-preserving scope comparison")
    allowed = DOSE_SCOPES if dose_match else MASKS
    if mode not in MODES or scope not in allowed or not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Invalid B4 credit mode, mask, or lambda")
    if mode == "sign_preserving" and coefficient > 1:
        raise ValueError("Sign-preserving B4 requires lambda <= 1")
    if sread not in (24., 32.):
        raise ValueError("B4 s_read must be 24 (main) or 32 (sensitivity)")
    if not coefficient:
        return None
    return dict(mode=mode, scope=scope, coefficient=coefficient, sread=sread,dose_match=dose_match,
                cards_path=os.environ["CAPTION_BBOX_CREDIT_CARDS"],
                auto_evidence=os.getenv("CAPTION_BBOX_CREDIT_AUTO_EVIDENCE","0")=="1",
                geometry_candidate=os.getenv("CAPTION_BBOX_CREDIT_GEOMETRY_CANDIDATE","0")=="1")


def contains(outer, inner):
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and outer[2] >= inner[2] and outer[3] >= inner[3])


def valid_box(box, wh):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(v) is int for v in box)
            and 0 <= box[0] < box[2] <= wh[0] and 0 <= box[1] < box[3] <= wh[1])


def card_enabled(card):
    """Strict, old root-reference, and new factwise candidate remain distinct."""
    return bool(card and (card.get("admitted", False) or (
        os.getenv("CAPTION_BBOX_CREDIT_AUTO_EVIDENCE", "0") == "1"
        and card.get("admission_tier") == "auto_root_reference"
        and card.get("auto_evidence_enabled") is True) or (
        os.getenv("CAPTION_BBOX_CREDIT_GEOMETRY_CANDIDATE", "0") == "1"
        and card.get("admission_tier") == "geometry_candidate"
        and card.get("geometry_candidate_enabled") is True)))


def card_tier(card):
    if card.get("admitted", False):
        return "strict"
    return "geometry_candidate" if card.get("geometry_candidate_enabled") is True else "auto_evidence"


def _validate_auto_evidence(card):
    """Verify the actual root/reference contract without claiming human completeness."""
    uid = card["uid"]
    ev = card["auto_evidence"]
    root, ref = ev["root_probe"], ev["reference_probe"]
    wh = card["original_wh"]
    sha = card["source_sha256"]
    if (card.get("admitted") is not False or card.get("fact_complete") is not False
            or card.get("identity_verified") is not False
            or card.get("admission_tier") != "auto_root_reference"
            or ev.get("proposed_coverage") != "complete"
            or root.get("source_sha256") != sha or ref.get("source_sha256") != sha
            or root.get("model") != ref.get("model") or not root.get("model")
            or root.get("budget") != 0 or root.get("temperature") != 0
            or ref.get("temperature") != 0 or ref.get("legal") is not True
            or not bool(ref.get("correct")) or bool(root.get("correct"))):
        raise ValueError(f"Invalid automatic evidence: {uid}")
    kind = ev.get("root_state")
    if kind == "legal_wrong":
        if root.get("legal") is not True:
            raise ValueError(f"Automatic root wrong was not legal: {uid}")
    elif kind == "crop_requested":
        if (root.get("legal") is not False or root.get("parsed", {}).get("kind") != "grounding"
                or set(root.get("errors", [])) != {"grounding_with_zero_budget"}
                or ev.get("root_request_valid_at_b5") is not True):
            raise ValueError(f"Automatic root crop request invalid: {uid}")
    else:
        raise ValueError(f"Invalid automatic root state: {uid}")
    views = ref["delivered"]["views"]
    if not 1 <= len(views) <= 5 or ref.get("budget") != len(views):
        raise ValueError(f"Invalid automatic reference budget: {uid}")
    for view in views:
        if (not valid_box(view["box"], wh) or not valid_box(view["requested_outer"], wh)
                or not contains(view["box"],view["requested_outer"])
                or not isinstance(view["shown"], list) or len(view["shown"]) != 2
                or not all(type(v) is int and v > 0 for v in view["shown"])):
            raise ValueError(f"Invalid automatic reference delivery: {uid}")
    root_shown = ev["root_shown"]
    if (not isinstance(root_shown, list) or len(root_shown) != 2
            or not all(type(v) is int and v > 0 for v in root_shown)):
        raise ValueError(f"Invalid automatic root presentation: {uid}")
    root_q = [quality(f,[0,0,*wh],root_shown,24.) for f in card["facts"]]
    gain = 0.
    for f, q in zip(card["facts"],root_q,strict=True):
        if q < 1 and not any(contains(v["box"],f["outer"]) for v in views):
            raise ValueError(f"Automatic reference does not cover unsaturated fact: {uid}")
        gain += max([q]+[quality(f,v["box"],v["shown"],24.) for v in views])-q
    if not gain > 0 or not math.isclose(gain/len(card["facts"]),ev["reference_gain"],rel_tol=1e-6,abs_tol=1e-9):
        raise ValueError(f"Automatic reference gain mismatch: {uid}")


@lru_cache(maxsize=4)
def load_cards(path):
    """Validate strict and explicitly labeled automatic evidence independently."""
    cards = {}
    with open(path) as stream:
        for line in stream:
            card = json.loads(line)
            uid = card["uid"]
            if uid in cards:
                raise ValueError(f"Duplicate B4 card: {uid}")
            cards[uid] = card
            strict = card.get("admitted", False)
            auto = card.get("auto_evidence_enabled") is True
            geometry = card.get("geometry_candidate_enabled") is True
            if not strict and not auto and not geometry:
                continue
            if sum(map(bool, (strict, auto, geometry))) != 1:
                raise ValueError(f"Ambiguous B4 admission tier: {uid}")
            wh = card["original_wh"]
            facts = card["facts"]
            if (not isinstance(wh, list) or len(wh) != 2 or not all(type(x) is int and x > 0 for x in wh)
                    or not re.fullmatch(r"[0-9a-f]{64}", card.get("source_sha256", "")) or not facts):
                raise ValueError(f"Incomplete B4 geometry: {uid}")
            if strict:
                root = card.get("root_probe", {})
                if (root.get("legal") is not True or root.get("correct") is not False
                        or root.get("budget") != 0 or root.get("temperature") != 0 or not root.get("model")
                        or card.get("fact_complete") is not True or card.get("identity_verified") is not True
                        or root.get("source_sha256") != card.get("source_sha256")):
                    raise ValueError(f"Incomplete B4 admission: {uid}")
            ids = [f["fact_id"] for f in facts]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Repeated physical fact ID: {uid}")
            for fact in facts:
                inner, outer = fact["inner"], fact["outer"]
                if not valid_box(inner, wh) or not valid_box(outer, wh) or not contains(outer, inner):
                    raise ValueError(f"Invalid admitted B4 geometry: {uid}/{fact['fact_id']}")
            if auto:
                _validate_auto_evidence(card)
            if geometry:
                if (card.get("admission_tier") != "geometry_candidate"
                        or card.get("admitted") is not False
                        or card.get("fact_complete") is not False
                        or card.get("identity_verified") is not False
                        or card.get("annotation_source_wh") != wh
                        or card.get("root_status", {}).get("state") == "legal_correct"):
                    raise ValueError(f"Invalid factwise geometry card: {uid}")
                exact = card.get("exact_training_pixels") is True
                alignment = card.get("coordinate_alignment") or {}
                if exact:
                    if card.get("annotation_source_sha256") != card["source_sha256"]:
                        raise ValueError(f"Invalid exact source: {uid}")
                elif (alignment.get("uid") != uid
                        or alignment.get("coordinate_mapping_verified") is not True
                        or alignment.get("identity_mapping") is not True
                        or alignment.get("mapping_matrix") != [[1,0,0],[0,1,0],[0,0,1]]
                        or alignment.get("training_sha256") != card["source_sha256"]
                        or alignment.get("annotation_source_sha256") != card.get("annotation_source_sha256")
                        or alignment.get("training_size") != wh or alignment.get("annotation_source_size") != wh):
                    raise ValueError(f"Missing identity source registration: {uid}")
                for fact in facts:
                    kind = fact.get("kind")
                    if (kind not in ("text","number","instance","attribute")
                            or fact.get("sread_px") != (32 if kind in ("text","number") else 48)
                            or fact.get("annotation_evidence") not in ("read_supported","lexical_partial_candidate",
                                "original_view_read_supported","geometry_proposal_only")):
                        raise ValueError(f"Invalid typed candidate fact: {uid}/{fact['fact_id']}")
    return cards


@lru_cache(maxsize=16384)
def _file_sha(path, size, mtime_ns):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def source_sha(path):
    stat = Path(path).stat()
    return _file_sha(str(path), stat.st_size, stat.st_mtime_ns)


def root_record(card_index, uid, image_path, original_wh, shown_wh):
    card = card_index.get(uid)
    if not card_enabled(card):
        return None
    if list(original_wh) != card["original_wh"] or source_sha(image_path) != card["source_sha256"]:
        return None
    return dict(uid=uid, source_sha256=card["source_sha256"], original_wh=list(original_wh),
                root_shown=list(shown_wh), admission_tier=card_tier(card), actions=[])


def quality(fact, window, shown, sread):
    """q(v,T): full outer/context containment, inner target delivered pixel scale."""
    if not contains(window, fact["outer"]):
        return 0.
    x0, y0, x1, y1 = window
    tx0, ty0, tx1, ty1 = fact["inner"]
    scale = min((tx1-tx0)*shown[0]/(x1-x0), (ty1-ty0)*shown[1]/(y1-y0))
    # The new opt-in card has a fact-specific scale; legacy cards keep the
    # uniform setting unchanged. This is a geometric proxy, not proven readability.
    return min(1., scale/fact.get("sread_px", sread))


def high_water(facts, original_wh, root_shown, actions, sread):
    """Per-physical-fact nonnegative increments; original view is t=0."""
    if not facts:
        raise ValueError("B4 admitted card has no facts")
    root = [0, 0, *original_wh]
    initial = [quality(f, root, root_shown, sread) for f in facts]
    high = initial.copy()
    result = []
    for action in actions:
        values = [quality(f, action["box_abs"], action["shown_wh"], sread) for f in facts]
        updated = [max(a, b) for a, b in zip(high, values, strict=True)]
        gain = sum(b-a for a, b in zip(high, updated, strict=True))/len(facts)
        result.append(dict(q=values, high=updated, g=gain))
        high = updated
    if not 0 <= sum(a["g"] for a in result) <= 1+1e-12:
        raise ValueError("B4 high-water increment exceeded its bound")
    return initial, result


def _decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _boundaries(tokenizer, ids, text):
    pieces = [_decode(tokenizer, [idx]) for idx in ids]
    if "".join(pieces) == text:
        bounds = [0]
        for piece in pieces:
            bounds.append(bounds[-1]+len(piece))
        return bounds
    # Byte-fallback / Unicode may make a partial prefix noncanonical. Never
    # re-encode the text: only use prefix boundaries proven on sampled IDs.
    result = []
    for i in range(len(ids)+1):
        prefix = _decode(tokenizer, ids[:i])
        result.append(len(prefix) if text.startswith(prefix) else None)
    return result


def _span(bounds, text, start, end, allow_whitespace=False):
    selected = []
    for index, (a, b) in enumerate(zip(bounds, bounds[1:])):
        if a is None or b is None or b <= a or max(a, start) >= min(b, end):
            continue
        if a < start and (not allow_whitespace or text[a:start].strip()):
            return None
        if b > end and (not allow_whitespace or text[end:b].strip()):
            return None
        selected.append(index)
    if not selected or selected != list(range(selected[0], selected[-1]+1)):
        return None
    if bounds[selected[0]] > start or bounds[selected[-1]+1] < end:
        return None
    return selected


def sampled_masks(tokenizer, sampled, parsed):
    """Map original sampled IDs to three masks; numeric spans must not overlap punctuation/source."""
    text = _decode(tokenizer, sampled)
    grounds, thinks = list(GROUNDING.finditer(text)), list(THINK.finditer(text))
    empty = dict.fromkeys(MASKS)
    direct_coord = (os.getenv("CAPTION_BBOX_CREDIT_GEOMETRY_CANDIDATE","0")=="1"
                    and os.getenv("CAPTION_BBOX_CREDIT_MASK","coord_box")=="coord_box"
                    and os.getenv("CAPTION_BBOX_CREDIT_DOSE_MATCH","0")=="0")
    if len(grounds) != 1:
        return empty
    if not direct_coord and (len(thinks) != 1 or thinks[0].end() > grounds[0].start()):
        return empty
    ground = grounds[0]
    think = thinks[0] if len(thinks)==1 and thinks[0].end()<=ground.start() else None
    bbox = BBOX.search(ground.group())
    if bbox is None or [float(bbox.group(i)) for i in range(1, 5)] != list(parsed["bbox"]):
        return empty
    bounds = _boundaries(tokenizer, sampled, text)
    turn = _span(bounds, text, think.start(), ground.end(), True) if think is not None else None
    grounding = _span(bounds, text, ground.start(), ground.end(), True)
    coord = []
    for i in range(1, 5):
        part = _span(bounds, text, ground.start()+bbox.start(i), ground.start()+bbox.end(i))
        if part is None:
            coord = None
            break
        coord.extend(part)
    if direct_coord:
        # Real executed grounding and exact numeric boundaries are sufficient
        # for the main coordinate arm; broad control masks need not exist.
        return dict(turn=turn, grounding=grounding, coord_box=coord)
    if turn is None or grounding is None or not set(grounding) <= set(turn):
        return empty
    if coord is not None and not set(coord) <= set(grounding):
        coord = None
    return dict(turn=turn, grounding=grounding, coord_box=coord)


def delivered_action(tokenizer, sampled, parsed, offset, actual_box, shown_wh, previous_boxes, original_wh, min_crop):
    """Record only a successfully committed environment receipt; geometry must match executor."""
    from crop_geometry import executed_box
    source = parsed["source"]
    index = 0 if source == "original_image" else int(source.split("_")[-1])
    if not 0 <= index < len(previous_boxes):
        raise ValueError("B4 executed receipt source is missing")
    expected = list(executed_box(parsed["bbox"], previous_boxes[index], original_wh, min_crop))
    if expected != list(actual_box):
        raise ValueError("B4 receipt differs from executed original-coordinate box")
    masks = sampled_masks(tokenizer, sampled, parsed)
    return dict(source=source, bbox=list(parsed["bbox"]), box_abs=expected, shown_wh=list(shown_wh),
                sampled=[offset, offset+len(sampled)], sampled_ids=list(sampled),
                masks={name: None if ids is None else [offset+i for i in ids] for name, ids in masks.items()})


def _delta(mode, coefficient, outcome, stock, gain):
    if mode == "additive":
        return coefficient*gain
    # Independent old sign-preserving control, not the mentor additive rule.
    return coefficient*gain*(0.5*max(stock, 0.) if outcome else max(-stock, 0.))


def apply_credit(stock, response_ids, response_mask, outcomes, groups, metadata, cards, settings):
    """Apply only local advantage changes. Rewards and returns remain untouched."""
    if settings is None or settings["coefficient"] == 0:
        return stock, {}, []
    if settings.get("dose_match"):
        return apply_dose_matched(stock,response_ids,response_mask,outcomes,groups,metadata,cards,settings)
    if stock.shape != response_ids.shape or stock.shape != response_mask.shape:
        raise ValueError("B4 response/advantage shape mismatch")
    if any(y not in (0, 1) for y in outcomes):
        raise ValueError("B4 expects strict binary Y")
    mode, scope = settings["mode"], settings["scope"]
    coefficient, sread = settings["coefficient"], settings["sread"]
    if (mode not in MODES or scope not in MASKS or coefficient < 0 or not math.isfinite(coefficient)
            or (mode == "sign_preserving" and coefficient > 1)):
        raise ValueError("Invalid B4 credit settings")
    stats = Counter()
    trace = []
    output = stock
    group_outcomes = defaultdict(list)
    for group, outcome, meta in zip(groups, outcomes, metadata, strict=True):
        if not meta.get("caption_excluded", False):
            group_outcomes[group].append(outcome)
    for i, (meta, outcome, group) in enumerate(zip(metadata, outcomes, groups, strict=True)):
        rec = meta.get("caption_bbox_credit")
        if meta.get("caption_excluded", False) or meta.get("caption_terminal") != "answer":
            continue
        card = cards.get(meta.get("caption_qid"))
        if not rec:
            if card_enabled(card):
                stats["missing_admitted_source_receipt"] += 1
            continue
        if (not card_enabled(card) or rec["uid"] != card["uid"]
                or rec["source_sha256"] != card["source_sha256"] or rec["original_wh"] != card["original_wh"]):
            stats["unverified_source_rows"] += 1
            continue
        actions = rec["actions"]
        # High water includes every delivered view, even if its token boundary
        # is ambiguous and that particular action cannot be credited.
        initial, signals = high_water(card["facts"], rec["original_wh"], rec["root_shown"], actions, sread)
        stats["admitted_rows"] += 1
        stats[card_tier(card)+"_rows"] += 1
        stats["delivered_actions"] += len(actions)
        row_trace = dict(uid=card["uid"], admission_tier=card_tier(card), group=str(group), y=outcome, root_q=initial, actions=[])
        cursor = 0
        for action, signal in zip(actions, signals, strict=True):
            ids = action["masks"].get(scope)
            start, end = action["sampled"]
            valid = (ids is not None and len(ids) > 0 and ids == sorted(set(ids))
                     and cursor <= start < end <= stock.shape[1] and len(action["sampled_ids"]) == end-start
                     and min(ids) >= start and max(ids) < end)
            cursor = end
            if valid:
                valid = (response_ids[i, start:end].tolist() == action["sampled_ids"]
                         and bool(response_mask[i, ids].all()))
            entry = {**signal, "source": action["source"], "box_abs": action["box_abs"],
                     "shown_wh": action["shown_wh"], "indices": ids if valid else None,
                     "sampled": action["sampled"], "sampled_ids": action["sampled_ids"],
                     "bbox": action["bbox"], "base_advantage": None, "delta": 0.}
            row_trace["actions"].append(entry)
            if not valid:
                stats["mask_abstain_actions"] += 1
                continue
            stats["aligned_actions"] += 1
            if signal["g"] <= 0:
                continue
            values = stock[i, ids]
            base = float(values[0])
            if not bool((values == base).all()):
                raise ValueError("B4 requires constant GRPO base advantage within each action")
            entry["base_advantage"] = base
            delta = _delta(mode, coefficient, outcome, base, signal["g"])
            if not delta:
                continue
            if output is stock:
                output = stock.clone()
            output[i, ids] += delta
            entry["delta"] = float(output[i, ids[0]]-stock[i, ids[0]])
            if not entry["delta"]:
                continue
            stats["changed_actions"] += 1
            kinds = group_outcomes[group]
            kind = "all_correct" if min(kinds)==1 else "all_wrong" if max(kinds)==0 else "mixed"
            stats[f"changed_{kind}_actions"] += 1
            stats["changed_tokens"] += len(ids)
            stats["seq_weighted_abs_delta"] += abs(entry["delta"])*len(ids)/int(response_mask[i].sum())
            stats["zero_base_changed_tokens"] += int((values==0).sum())
            stats["wrong_to_positive_tokens"] += int(((values<0)&(output[i,ids]>0)).sum())
        trace.append(row_trace)
    _tier_group_stats(stats, trace)
    return output, dict(stats), trace



def matched_masks(action, response_ids, response_mask, uid, cursor=0):
    """Common eligibility for every arm. Wrong positions are fixed by sampled IDs."""
    start,end = action["sampled"]
    mask = response_mask.bool()
    if not (cursor <= start < end <= len(mask) and len(action["sampled_ids"]) == end-start):
        return None
    if response_ids[start:end].tolist() != action["sampled_ids"]:
        return None
    masks = {name:action["masks"].get(name) for name in MASKS}
    if any(not ids or ids!=sorted(set(ids)) or min(ids)<start or max(ids)>=end
           or not bool(mask[ids].all()) for ids in masks.values()):
        return None
    coord = set(masks["coord_box"])
    if not coord <= set(masks["grounding"]) <= set(masks["turn"]):
        return None
    other = sorted(set(masks["turn"])-coord)
    if len(other)<len(coord):
        return None
    key = json.dumps([uid,start,action["sampled_ids"]],separators=(",",":")).encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8],"big"))
    masks["wrong"] = sorted(rng.sample(other,len(coord)))
    return masks


def apply_dose_matched(stock,response_ids,response_mask,outcomes,groups,metadata,cards,settings):
    """Same g, eligible actions and seq dose for coord, wrong, grounding, turn and trajectory."""
    import torch
    if (stock.shape!=response_ids.shape or stock.shape!=response_mask.shape
            or len(metadata)!=stock.shape[0] or len(groups)!=len(metadata) or len(outcomes)!=len(metadata)):
        raise ValueError("B4 matched-dose shape mismatch")
    coefficient,scope,sread = settings["coefficient"],settings["scope"],settings["sread"]
    if settings["mode"]!="sign_preserving" or scope not in DOSE_SCOPES or not 0<=coefficient<=1:
        raise ValueError("B4 scope comparison requires sign-preserving lambda in [0,1]")
    if coefficient==0:
        return stock,{},[]
    if any(y not in (0,1) for y in outcomes):
        raise ValueError("B4 expects binary outcome Y")
    out=stock
    stats=Counter()
    trace=[]
    expected_dose=torch.zeros(stock.shape[0],dtype=torch.float64)
    group_outcomes=defaultdict(set)
    for group,y,meta in zip(groups,outcomes,metadata,strict=True):
        if not meta.get("caption_excluded",False):
            group_outcomes[group].add(y)
    for i,(m,y,group) in enumerate(zip(metadata,outcomes,groups,strict=True)):
        if m.get("caption_excluded",False) or m.get("caption_terminal")!="answer":
            continue
        card=cards.get(m.get("caption_qid"))
        receipt=m.get("caption_bbox_credit")
        if (not receipt or not card_enabled(card)
                or receipt["uid"]!=card["uid"] or receipt["source_sha256"]!=card["source_sha256"]
                or receipt["original_wh"]!=card["original_wh"]):
            continue
        actions=receipt["actions"]
        root,signals=high_water(card["facts"],receipt["original_wh"],receipt["root_shown"],actions,sread)
        row=dict(uid=card["uid"],admission_tier=card_tier(card),group=str(group),y=y,root_q=root,actions=[])
        L=int(response_mask[i].sum())
        broadcast_mass=0.
        cursor=0
        stats["admitted_rows"]+=1
        stats[card_tier(card)+"_rows"]+=1
        for action,signal in zip(actions,signals,strict=True):
            masks=matched_masks(action,response_ids[i],response_mask[i],card["uid"],cursor)
            cursor=action["sampled"][1]
            entry={**signal,"source":action["source"],"box_abs":action["box_abs"],"shown_wh":action["shown_wh"],
                   "sampled":action["sampled"],"sampled_ids":action["sampled_ids"],"masks":masks,
                   "reference_mass":0.,"delta":0.}
            row["actions"].append(entry)
            if masks is None:
                stats["common_abstain_actions"]+=1
                continue
            stats["common_aligned_actions"]+=1
            if group_outcomes[group]!={0,1} or signal["g"]<=0:
                continue
            coord=masks["coord_box"]
            base=float(stock[i,coord[0]])
            # GRPO has one scalar for the entire valid sequence.
            if not bool((stock[i,response_mask[i].bool()]==base).all()):
                raise ValueError("Nonconstant base GRPO advantage in matched scope comparison")
            delta=_delta("sign_preserving",coefficient,y,base,signal["g"])
            mass=delta*len(coord)
            if not mass:
                continue
            expected_dose[i]+=mass/L
            entry["reference_mass"]=mass
            entry["base_advantage"]=base
            stats["changed_actions"]+=1
            stats["changed_nested_actions" if action["source"]!="original_image" else "changed_original_actions"]+=1
            if scope=="trajectory":
                broadcast_mass+=mass
            else:
                ids=masks[scope]
                inc=mass/len(ids)
                if out is stock:out=stock.clone()
                out[i,ids]+=inc
                entry["delta"]=inc
        if broadcast_mass:
            if out is stock:out=stock.clone()
            out[i,response_mask[i].bool()]+=broadcast_mass/L
            row["trajectory_delta"]=broadcast_mass/L
        row["expected_seq_dose"]=float(expected_dose[i])
        trace.append(row)
    diff=(out-stock).detach()
    actual=(diff.abs().sum(-1).double()/response_mask.sum(-1).clamp_min(1)).cpu()
    if not torch.allclose(actual,expected_dose,atol=2e-7,rtol=1e-5):
        raise RuntimeError("B4 matched sequence dose differs from coordinate reference")
    if bool((diff[~response_mask.bool()]!=0).any()) or bool(((stock<0)&(out>0)).any()):
        raise RuntimeError("Matched B4 violated response mask or sign preservation")
    stats.update(changed_tokens=int((diff!=0).sum()),changed_rows=int((diff!=0).any(-1).sum()),
                 expected_D=float(expected_dose.mean()),actual_D=float(actual.mean()),
                 max_per_trajectory_dose_error=float((actual-expected_dose).abs().max()))
    _tier_group_stats(stats, trace)
    return out,dict(stats),trace


def _tier_group_stats(stats, trace):
    for tier in ("strict", "auto_evidence", "geometry_candidate"):
        rs = [r for r in trace if r.get("admission_tier") == tier]
        stats[tier+"_groups"] = len({r["group"] for r in rs})
        stats[tier+"_changed_groups"] = len({r["group"] for r in rs if any(
            a.get("delta",0.) != 0. or a.get("reference_mass",0.) != 0. for a in r["actions"])})
    stats["changed_groups"] = sum(stats[tier+"_changed_groups"] for tier in
                                  ("strict","auto_evidence","geometry_candidate"))


def apply_batch(data, cfg):
    result, stats, trace = apply_credit(data.batch["advantages"], data.batch["responses"],
        data.batch["response_mask"], data.batch["token_level_rewards"].sum(-1).tolist(),
        data.non_tensor_batch["uid"], data.non_tensor_batch["multi_modal_data"],
        load_cards(cfg["cards_path"]), cfg)
    data.batch["advantages"] = result
    path = os.getenv("CAPTION_BBOX_CREDIT_LOG")
    if path:
        with open(path, "a") as stream:
            stream.write(json.dumps(dict(settings=cfg, stats=stats, rows=trace), ensure_ascii=False)+"\n")
    print("[bbox-credit] "+json.dumps(stats,sort_keys=True),flush=True)
    return stats
