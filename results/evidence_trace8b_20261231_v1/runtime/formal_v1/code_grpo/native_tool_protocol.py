"""C1-tool prompt and receipt rendering for the Qwen GRPO adapter."""
import re

import baseline_tools as tools
from benchmark_cases import prompt_suffix

ANSWER = re.compile(r"<answer>[^<>]+</answer>", re.S)


def initial_text(processor, question, answer_kind, budget):
    if tools.BBOX_SCALE != 1000:
        raise ValueError("Native GRPO requires the C1-tool [0,1000] schema")
    messages = [
        {"role": "system", "content": tools.NATIVE_SYSTEM},
        {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question + prompt_suffix("native", answer_kind, budget)}
        ]},
    ]
    return processor.apply_chat_template(messages, tools=[tools.ZOOM_TOOL], add_generation_prompt=True, tokenize=False)


def receipt_text(processor, replies, last_token):
    """Use the checkpoint chat template and preserve the original sampled IDs."""
    assistant = {"role": "assistant", "content": ""}
    kwargs = dict(tokenize=False)
    prefix = processor.apply_chat_template([assistant], **kwargs)
    rendered = processor.apply_chat_template([assistant, *replies], add_generation_prompt=True, **kwargs)
    if not rendered.startswith(prefix):
        raise ValueError("Qwen chat template changed the tool-reply prefix")
    suffix = rendered[len(prefix):]
    im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    return suffix if last_token == im_end else "<|im_end|>" + suffix


def advance(state, text, final_round):
    """Return C1-tool replies and their crops in prompt order."""
    env = state["env"]
    calls = tools.TOOL_RE.findall(text)
    if not calls:
        state["terminal"] = "answer" if "<tool_call>" not in text and ANSWER.search(text) else "invalid"
        return [], []
    if state.get("native_budget_reply"):
        state["last_round_grounding"] = True
        state["terminal"] = "no_answer"
        return [], []

    if not env.remaining:
        state["native_budget_reply"] = True
        notice = f"{tools.BUDGET_EXHAUSTED}\n{tools.remaining_text(0)}"
        return [{"role": "tool", "content": [{"type": "text", "text": notice}]}], []
    if final_round:
        state["last_round_grounding"] = True
        state["terminal"] = "no_answer"
        return [], []

    from present import MIN_CROP_PX, present

    replies, images = [], []
    for call in calls:
        try:
            if not env.remaining:
                raise ValueError("crop budget exhausted")
            idx, bbox, box, image = tools.run_crop(call, env.full, env.boxes, min_px=MIN_CROP_PX)
        except (ValueError, TypeError) as exc:
            content = [{"type": "text", "text": f"Error: {exc}\n{tools.remaining_text(env.remaining)}"}]
            event = {"turn": len(state.get("audit_turns", [])), "raw": call, "error": str(exc)}
        else:
            env.boxes.append(box)
            env.crops += 1
            images.append(present(image))
            content = [{"type": "image"}, {"type": "text", "text": "\n" + tools.remaining_text(env.remaining)}]
            event = {"turn": len(state.get("audit_turns", [])), "img_idx": idx, "bbox_2d": bbox,
                     "box_abs": list(box), "image_size": list(images[-1].size)}
        state.setdefault("native_calls", []).append(event)
        replies.append({"role": "tool", "content": content})
    return replies, images
