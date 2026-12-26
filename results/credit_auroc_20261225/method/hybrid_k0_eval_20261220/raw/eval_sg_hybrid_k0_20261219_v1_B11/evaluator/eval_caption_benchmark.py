"""Qwen and InternVL benchmark evaluation using the caption v5.1 training protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

from PIL import Image

from cls12_answers import score
from ivl_adapter import pixel_note as ivl_pixel_note
from present import present, proto
from traj_utils import stable_seed

MAX_LEN = 32768
MAX_GENERATED = 8192

def caption_system(budget, *, equal_budget=False):
    if equal_budget or budget > 8:
        count = {0: "zero", 1: "one", 5: "five", 11: "eleven"}.get(budget, str(budget))
        return proto.SYSTEM.replace("At most eight crops", f"At most {count} crops")
    return proto.SYSTEM


def caption_first_turn(case, env, budget, family="qwen", *, equal_budget=False):
    extra = []
    for name in case["images"][1:]:
        with Image.open(name) as image:
            rgb = image.convert("RGB")
            extra.append((image.size, rgb if family == "internvl" else present(rgb)))
    names = ["original_image", *(f"reference_image_{i}" for i in range(2, len(extra) + 2))]
    question = re.sub(r"<image\s+(\d+)>", lambda m: f"[{names[int(m[1]) - 1]}]", case["question"])
    head, tail = proto.first_user_text(question, src_wh=env.full.size, shown_wh=env.images[0].size,
                                      budget=budget, for_export=True)
    if family == "internvl":
        head = head.replace(proto.pixel_note(env.full.size, env.images[0].size), ivl_pixel_note(env.full.size))
    content = [{"type": "text", "text": head + "\n"}, {"type": "image"}]
    for label, (raw_size, shown) in zip(names[1:], extra):
        note = ivl_pixel_note(raw_size) if family == "internvl" else proto.pixel_note(raw_size, shown.size)
        content.extend([{"type": "text", "text": f"\nQuestion reference [{label}]. {note}\n"}, {"type": "image"}])
    if extra:
        content.append({"type": "text", "text": "\nReference images are for reading the question. "
                        "Crop calls use original_image or an observation_k."})
    content.append({"type": "text", "text": tail})
    messages = [{"role": "system", "content": caption_system(budget, equal_budget=equal_budget)},
                {"role": "user", "content": content}]
    return messages, [env.images[0], *(shown for _, shown in extra)]


class Trajectory:
    def __init__(self, case, sample, env, budget, family="qwen", *, equal_budget=False):
        self.case, self.sample, self.env = case, sample, env
        self.budget = budget
        self.equal_budget = equal_budget
        self.budget_reply = False
        self.msgs, self.images = caption_first_turn(case, env, budget, family, equal_budget=equal_budget)
        self.turns = []
        self.gen_tokens = 0
        self.prompt_tokens = 0
        self.end = None
        self.error = None

    def record(self):
        final = self.turns[-1]["text"] if self.turns else ""
        strict = score(final if self.end == "answer" else "", self.case)["strict"]
        pred, fmt, ok = strict["answer"], int(strict["answer"] is not None), strict["correct"]
        return dict(uid=self.case["uid"], sample_idx=self.sample, benchmark=self.case["benchmark"],
                    sft_image_exact=self.case["sft_image_exact"], cycle=self.case["cycle"],
                    gt=self.case["answer"], pred=pred, format_ok=fmt, ok=ok,
                    end=self.end, error=self.error, n_crops=self.env.crops, boxes_abs=self.env.boxes[1:],
                    crops_remaining=self.env.remaining, prompt_tokens=self.prompt_tokens, gen_tokens=self.gen_tokens,
                    protocol_clean=self.end == "answer" and all(not t["check_errors"] for t in self.turns),
                    final_text=final, turns=self.turns)


def finish_turn(st, output, tokenizer, budget):
    text = tokenizer.decode(list(output.token_ids), skip_special_tokens=False)
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    st.gen_tokens += len(output.token_ids)
    parsed = proto.parse_step(text)
    errors = proto.check_step(parsed, expected_step=len(st.turns) + 1, crops_used=st.env.crops,
                              available=st.env.available, budget=budget)
    kind = parsed.get("kind")
    turn = dict(text=text, finish=output.finish_reason, parsed=parsed, check_errors=errors)
    st.turns.append(turn)
    if st.budget_reply and (kind != "answer" or output.finish_reason == "length"):
        st.end = "budget_no_answer"
    elif output.finish_reason == "length":
        st.end = "truncated"
    elif kind == "answer":
        if st.budget_reply and not score(text, st.case)["loose"]["answer"]:
            st.end = "budget_no_answer"
        else:
            st.end = "answer"
    elif kind != "grounding":
        st.end = "missing_caption_action"
    elif st.equal_budget and not st.env.remaining:
        from baseline_tools import BUDGET_EXHAUSTED
        st.budget_reply = True
        notice = f"Step: {len(st.turns)+1}\nAvailable views: {', '.join(st.env.available)}.\nRemaining crop calls: 0.\n{BUDGET_EXHAUSTED}"
        turn.update(crops_remaining=0, budget_notice=notice)
        st.msgs.extend([{"role": "assistant", "content": parsed["text"]}, {"role": "user", "content": notice}])
    elif errors:
        st.end = "crop_budget" if not st.env.remaining else "invalid_caption_action"
    else:
        receipt = st.env.step(parsed)
        if receipt is None:
            st.end = "invalid_caption_action"
            return
        turn["box_abs"] = list(st.env.boxes[-1])
        turn["crops_remaining"] = st.env.remaining
        turn["image_size"] = list(receipt["image"].size)
        turn["receipt"] = {key: receipt[key] for key in ("head","tail")}
        st.images.append(receipt["image"])
        st.msgs.extend([{"role": "assistant", "content": parsed["text"]},
                        {"role": "user", "content": [{"type": "text", "text": receipt["head"] + "\n"},
                                                     {"type": "image"},
                                                     {"type": "text", "text": receipt["tail"]}]}])


def encode_prompt(st, proc, family, raw_image_prompt):
    if family == "internvl":
        messages = []
        for msg in st.msgs:
            content = msg["content"]
            if isinstance(content, list):
                content = "".join(proc.image_token if part["type"] == "image" else part["text"] for part in content)
            messages.append({"role": msg["role"], "content": content})
        text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        enc = proc(images=st.images, text=[text], return_tensors="pt")
        return {"prompt": text, "multi_modal_data": {"image": st.images}}, len(enc["input_ids"][0])
    text = proc.apply_chat_template(st.msgs, add_generation_prompt=True, tokenize=False)
    enc = proc(images=st.images, text=[text], add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"][0].tolist()
    raw = raw_image_prompt(ids, enc["image_grid_thw"].tolist(), proc)
    return {"prompt_token_ids": raw, "multi_modal_data": {"image": st.images}}, len(ids)


def evaluate(a, budget, cases, llm, proc, sampling_params, crop_env, raw_image_prompt):
    tag = f"{a.tag}_caption{budget}"
    out_dir = a.out_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"traj_{tag}.jsonl"
    header_path = out_dir / f"header_{tag}.json"
    header = dict(tag=tag, model=str(a.model), family=a.family, mode=f"caption{budget}", budget=budget,
                  benchmark_file=str(a.benchmark_file), n_questions=len(cases), samples=a.samples,
                  temperature=a.temperature, seed_base=a.seed_base, system=caption_system(budget),
                  max_context=MAX_LEN, max_generated=MAX_GENERATED,
                  benchmark_sha256=hashlib.sha256(a.benchmark_file.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    done = set()
    if path.exists():
        if json.loads(header_path.read_text()) != header:
            raise ValueError("Run settings differ from the saved trajectories")
        with path.open() as stream:
            done = {(r["uid"], r["sample_idx"]) for r in map(json.loads, stream)}
    else:
        header_path.write_text(json.dumps(header, indent=2, ensure_ascii=False) + "\n")
    count, correct = 0, 0
    with path.open("a") as out:
        for start in range(0, len(cases), a.chunk):
            states = [Trajectory(case, sample, crop_env(case["images"][0]), budget, a.family)
                      for case in cases[start:start+a.chunk] for sample in range(a.samples)
                      if (case["uid"], sample) not in done]
            for _ in range(budget + 1):
                live, prompts, settings = [], [], []
                for st in states:
                    if st.end:
                        continue
                    try:
                        prompt, token_count = encode_prompt(st, proc, a.family, raw_image_prompt)
                        remaining = min(MAX_GENERATED-st.gen_tokens, MAX_LEN-token_count)
                        if remaining < 64:
                            st.end = "overlong"
                            continue
                    except Exception as exc:
                        st.end, st.error = "error", f"prompt:{type(exc).__name__}:{exc}"
                        continue
                    st.prompt_tokens += token_count
                    live.append(st)
                    prompts.append(prompt)
                    settings.append(sampling_params(max_tokens=remaining, temperature=a.temperature, top_p=1.0,
                                                   seed=stable_seed(a.seed_base, st.case["uid"], st.sample, len(st.turns))))
                if not live:
                    break
                outputs = llm.generate(prompts, settings, use_tqdm=False)
                for st, item in zip(live, outputs, strict=True):
                    finish_turn(st, item.outputs[0], proc.tokenizer, budget)
            for st in states:
                if st.end is None:
                    st.end = "round_limit"
                record = st.record()
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                correct += record["ok"]
            out.flush()
            print(f"[{tag}] {min(start+a.chunk,len(cases))}/{len(cases)} q, {count} samples, "
                  f"acc {correct / max(1,count):.3f}", flush=True)
    print("DONE", path, flush=True)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--benchmark-file", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--family", choices=("qwen", "internvl"), default="qwen")
    p.add_argument("--budget", choices=(0, 5, 11), required=True, type=int, nargs="+")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed-base", type=int, default=20261017)
    a = p.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from code_grpo.caption_contracts import raw_image_prompt
    if a.family == "internvl":
        from code_ivl import caption_env
    else:
        from code_grpo import caption_env

    with a.benchmark_file.open() as stream:
        cases = [json.loads(line) for line in stream]
    print(f"{a.tag} GPU {torch.cuda.get_device_name(0)}", flush=True)
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    mm_limit = {"image": max(len(c["images"]) for c in cases) + max(a.budget)}
    if a.family == "internvl":
        assert proc.image_processor.crop_to_patches and proc.image_processor.max_patches == 12
        mm_limit["video"] = 0
    if 11 in a.budget:
        proto.MAX_CROPS = 11
    llm = LLM(model=str(a.model), trust_remote_code=True, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=MAX_LEN, limit_mm_per_prompt=mm_limit, seed=a.seed_base)
    for budget in a.budget:
        caption_env.MAX_CROPS = budget
        evaluate(a, budget, cases, llm, proc, SamplingParams, caption_env.CropEnv, raw_image_prompt)


if __name__ == "__main__":
    main()
