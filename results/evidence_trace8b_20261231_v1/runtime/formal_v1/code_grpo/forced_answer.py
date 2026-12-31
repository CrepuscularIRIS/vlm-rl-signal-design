"""Build stop-branch requests without altering the sampled rollout state."""
from copy import deepcopy
import re

_HEADER = "<think>\nStep {step} |"
_REMAINING = re.compile(r"Remaining crop calls: \d+\.")


def caption_zero_tail(tail, proto):
    updated, n = _REMAINING.subn("Remaining crop calls: 0.", tail)
    if n != 1:
        raise ValueError(f"Expected one crop budget in receipt: {tail!r}")
    return updated if updated.endswith(proto.FINAL_SUFFIX) else updated+proto.FINAL_SUFFIX


def native_zero_receipts(receipts, tools):
    """Force an answer while keeping the final observation in the conversation."""
    result = deepcopy(receipts)
    for part in result[-1]:
        if part["type"] == "text":
            part["text"] = "\n"+tools.remaining_text(0)
    result.append([{"type":"text", "text":tools.BUDGET_EXHAUSTED}])
    return result


def prefix(step, word=None):
    head = _HEADER.format(step=step)
    return head if word is None else head+" "+word


def prefill(request, tokenizer, step, word=None):
    inserted = tokenizer.encode(prefix(step, word), add_special_tokens=False)
    return dict(request, prompt_token_ids=[*request["prompt_token_ids"], *inserted])


def caption_probe_requests(ids, grid, images, receipt, step, proc, proto, raw_image_prompt):
    prompt = {"prompt_token_ids":raw_image_prompt(ids,grid,proc), "multi_modal_data":{"image":list(images)}}
    raw = prompt["prompt_token_ids"]
    tokenizer = proc.tokenizer
    if raw[-len(receipt):] != receipt:
        raise ValueError("S-env segment does not match the current raw prompt suffix")
    text = tokenizer.decode(receipt, skip_special_tokens=False)
    terminator = "<|im_end|>\n<|im_start|>assistant\n"
    if not text.endswith(terminator):
        raise ValueError("S-env must end at the assistant boundary")
    # Retain the original prefix verbatim, including sampled assistant ids. Re-encode only environment tokens.
    env_text = caption_zero_tail(text.removesuffix(terminator), proto)+terminator
    env_ids = tokenizer.encode(env_text, add_special_tokens=False)
    return {"word":prefill(prompt,tokenizer,step,"commit"),
            "env":dict(prompt,prompt_token_ids=raw[:-len(receipt)]+env_ids),
            "gate":prefill(prompt,tokenizer,step)}


def score_training(text, target, expected_step, available, budget, proto, compute_score, finish):
    """Same terminal check and single tagged answer rule as the caption rollout reward."""
    parsed = proto.parse_step(text.strip())
    errors = proto.check_step(parsed,expected_step=expected_step,crops_used=len(available)-1,
                              available=available,budget=budget)
    valid = finish != "length" and not errors and parsed.get("kind") == "answer"
    score, = compute_score([{"response":text if valid else "", "ground_truth":target}])
    return int(score), valid, errors
