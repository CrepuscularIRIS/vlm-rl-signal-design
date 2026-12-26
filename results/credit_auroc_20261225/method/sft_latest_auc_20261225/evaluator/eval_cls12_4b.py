"""Run one condition from the Class 1/2 benchmark matrix."""
import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import time

from PIL import Image

from benchmark_cases import prompt_suffix, question_parts
from cls12_answers import score
from eval_caption_benchmark import MAX_GENERATED, MAX_LEN, Trajectory, finish_turn
from present import MIN_CROP_PX, present, proto
from traj_utils import stable_seed

CELLS = {
    "C1-direct": ("base", "answer", None), "C1-cot": ("base", "direct", None), "C1-tool": ("base", "native", None),
    "C2-direct": ("sft", "answer", None), "C2-cot": ("sft", "direct", None), "C2-tool": ("sft", "native", None),
    "A-cap0": ("sft", "caption", 0), "A-cap5": ("sft", "caption", 5),
    "A-cap0b": ("base", "caption", 0), "A-cap5b": ("base", "caption", 5),
}
NATIVE_BUDGET = 8


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def answer_text(output, tokenizer):
    return tokenizer.decode(list(output.token_ids), skip_special_tokens=False).replace(
        "<|im_end|>", "").replace("<|endoftext|>", "").strip()


def tool_system(tools, family):
    if family == "qwen":
        return tools.NATIVE_SYSTEM
    schema = json.dumps(tools.ZOOM_TOOL, ensure_ascii=False)
    return (tools.NATIVE_SYSTEM + "\n\n# Tools\n<tools>\n" + schema +
            "\n</tools>\nReturn a JSON object with name and arguments in <tool_call></tool_call>.")


class Native:
    def __init__(self, case, sample, mode, tools, family="qwen", *, budget=NATIVE_BUDGET, equal_budget=False):
        self.case, self.sample, self.mode, self.tools = case, sample, mode, tools
        self.family = family
        self.budget, self.equal_budget, self.budget_reply = budget, equal_budget, False
        self.originals = []
        for path in case["images"]:
            with Image.open(path) as image:
                self.originals.append(image.convert("RGB"))
        parts, self.indices = question_parts(case["question"], len(self.originals))
        self.sources = [(0, 0, self.originals[i].width, self.originals[i].height) for i in self.indices]
        self.images = [self.present_view(self.originals[i]) for i in self.indices]
        user = [{"type": "image"} if part is None else {"type": "text", "text": part}
                for part in parts if part != ""]
        user.append({"type": "text", "text": prompt_suffix(mode, case["answer_kind"], budget)})
        self.msgs = ([{"role": "system", "content": tool_system(tools, family)}] if mode == "native" else [])
        self.msgs.append({"role": "user", "content": user})
        self.turns, self.boxes = [], []
        self.end = self.error = None
        self.prompt_tokens = self.gen_tokens = 0

    def present_view(self, image):
        return image if self.family == "internvl" else present(image)

    def for_sample(self, sample):
        """Reuse immutable decoded originals and initial images across samples."""
        state = copy(self)
        state.sample = sample
        for key in ("indices", "sources", "images", "msgs", "turns", "boxes"):
            setattr(state, key, getattr(self, key).copy())
        return state

    def receipt(self, message, image=False):
        text = self.tools.remaining_text(self.budget-len(self.boxes))
        content = [{"type": "image"}, {"type": "text", "text": "\n"+text}] if image else [
            {"type": "text", "text": f"{message}\n{text}"}
        ]
        if self.family == "internvl":
            content = [{"type": "text", "text": "<tool_response>\n"}, *content,
                       {"type": "text", "text": "\n</tool_response>"}]
        self.msgs.append({"role": "user" if self.family == "internvl" else "tool", "content": content})
        if self.equal_budget:
            self.turns[-1].setdefault("receipts", []).append(content)

    def advance(self, output, tokenizer):
        text = answer_text(output, tokenizer)
        self.gen_tokens += len(output.token_ids)
        turn = dict(text=text, finish=output.finish_reason, n_tokens=len(output.token_ids))
        self.turns.append(turn)
        calls = self.tools.TOOL_RE.findall(text) if self.mode == "native" else []
        if self.budget_reply and (calls or "<tool_call>" in text or output.finish_reason == "length"
                                  or not score(text, self.case)["loose"]["answer"]):
            self.end = "budget_no_answer"
        elif output.finish_reason == "length":
            self.end = "truncated"
        elif not calls:
            self.end = "invalid" if self.mode == "native" and "<tool_call>" in text else "answer"
        elif len(self.boxes) >= self.budget:
            turn["tools"] = [attempt(raw, "crop budget exhausted") for raw in calls]
            if self.equal_budget:
                self.budget_reply = True
                self.msgs.append({"role": "assistant", "content": text})
                self.receipt(self.tools.BUDGET_EXHAUSTED)
            else:
                self.end = "crop_budget"
        else:
            self.msgs.append({"role": "assistant", "content": text})
            turn["tools"] = []
            for raw in calls:
                event = attempt(raw)
                turn["tools"].append(event)
                try:
                    if len(self.boxes) >= self.budget:
                        raise ValueError("crop budget exhausted")
                    idx, _, box, crop = self.tools.run_crop(raw, self.originals, self.sources, self.indices,
                                                            min_px=MIN_CROP_PX if self.equal_budget else 32)
                    shown = self.present_view(crop)
                except (ValueError, TypeError) as exc:
                    event.update(rejected=True, error=f"{type(exc).__name__}:{exc}")
                    self.receipt(f"Error: {exc}")
                    continue
                event.update(rejected=False, img_idx=idx, box_abs=box)
                self.boxes.append(dict(img_idx=idx, original_idx=self.indices[idx], box=box,
                                       size=shown.size, raw_size=crop.size))
                self.sources.append(box)
                self.indices.append(self.indices[idx])
                self.images.append(shown)
                self.receipt("", image=True)


def attempt(raw, error=None):
    bbox = None
    try:
        args = json.loads(raw).get("arguments")
        candidate = args.get("bbox_2d") if isinstance(args, dict) else None
        if isinstance(candidate, list) and len(candidate) == 4 and all(
            type(v) in (int, float) and -float("inf") < v < float("inf") for v in candidate
        ):
            bbox = candidate
    except (ValueError, TypeError, AttributeError):
        pass
    return {"raw": raw, "bbox_2d": bbox, "in_unit_interval": None if bbox is None else all(0 <= v <= 1 for v in bbox),
            "rejected": error is not None, "error": error}


def record(state, cell):
    case = state.case
    final = state.turns[-1]["text"] if state.turns else ""
    end = state.end or "round_limit"
    if end in ("overlong", "truncated"):
        end = "truncated"
    if end in ("error", "missing_caption_action", "invalid_caption_action"):
        end = "invalid"
    result = score(final if not state.equal_budget or end == "answer" else "", case)
    caption = isinstance(state, Trajectory)
    boxes = state.env.boxes[1:] if caption else state.boxes
    events = [e for t in state.turns for e in t.get("tools", [])]
    if caption:
        events += [dict(bbox_2d=t["parsed"].get("bbox"), rejected="box_abs" not in t,
                        error=t["check_errors"]) for t in state.turns if t["parsed"].get("kind") == "grounding"]
    return dict(cell=cell, uid=case["uid"], sample_idx=state.sample, benchmark=case["benchmark"],
                answer_kind=case["answer_kind"], gt=case["answer"], strict=result["strict"], loose=result["loose"],
                end=end, raw_end=state.end, error=state.error, n_crops=len(boxes), boxes_abs=boxes,
                rejected_tool_calls=sum(e["rejected"] for e in events),
                tool_calls=len(events), numeric_native_boxes=sum(e.get("bbox_2d") is not None for e in events) if not caption else 0,
                native_boxes_in_unit_interval=sum(e.get("in_unit_interval") is True for e in events),
                protocol_clean=end=="answer" and all(not t["check_errors"] for t in state.turns) if caption else None,
                prompt_tokens=state.prompt_tokens, gen_tokens=state.gen_tokens, final_text=final,
                initial_prompt=state.initial_prompt, turns=state.turns,
                images=case["images"], presented_images=[list(image.size) for image in state.images])


def encode(state, proc, family, native_schema, raw_image_prompt):
    if family == "internvl":
        messages = []
        for msg in state.msgs:
            content = msg["content"]
            if isinstance(content, list):
                content = "".join(proc.image_token + "\n" if part["type"] == "image" else part["text"]
                                  for part in content)
            messages.append({"role": msg["role"], "content": content})
        text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = proc(images=state.images, text=[text], return_tensors="pt")["input_ids"][0]
        return text, {"prompt": text, "multi_modal_data": {"image": state.images}}, len(ids)
    text = proc.apply_chat_template(state.msgs, tools=native_schema, add_generation_prompt=True, tokenize=False)
    encoded = proc(images=state.images, text=[text], add_special_tokens=False, return_tensors="pt")
    ids = encoded["input_ids"][0].tolist()
    raw = raw_image_prompt(ids, encoded["image_grid_thw"].tolist(), proc)
    return text, {"prompt_token_ids": raw, "multi_modal_data": {"image": state.images}}, len(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, choices=CELLS)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--family", choices=("qwen", "internvl"), default="qwen")
    parser.add_argument("--scope", choices=("smoke", "pilot", "full", "focus"), default="pilot")
    parser.add_argument("--benchmark-file", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--chunk", default=4, type=int)
    parser.add_argument("--crop-budget", type=int, choices=(1, 5, 8, 11))
    parser.add_argument("--native-bbox-scale", type=int, choices=(1, 1000), default=1000)
    parser.add_argument("--mixed-draws", action="store_true", help="Use four MME Lite draws and one draw elsewhere.")
    parser.add_argument("--equal-budget", action="store_true")
    parser.add_argument("--tag")
    a = parser.parse_args()
    model_key, mode, budget = CELLS[a.cell]
    if a.equal_budget and (a.crop_budget is None or mode not in ("native", "caption")):
        parser.error("--equal-budget requires a tool cell and --crop-budget")
    if a.crop_budget is not None and mode == "caption":
        budget = a.crop_budget
    native_budget = a.crop_budget if mode == "native" and a.crop_budget is not None else NATIVE_BUDGET
    tag = a.tag or a.cell
    model = a.base if model_key == "base" else a.sft
    if model is None:
        parser.error("--sft is required for SFT cells")
    if a.family == "internvl" and budget is not None:
        parser.error("Use eval_caption_benchmark.py for InternVL caption evaluation")
    os.environ["FORMAL_V1_NATIVE_BBOX_SCALE"] = str(a.native_bbox_scale)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    import baseline_tools as tools
    if tools.BBOX_SCALE != a.native_bbox_scale:
        raise ValueError("Native bbox schema disagrees with requested scale")
    from code_grpo import caption_env
    from code_grpo.caption_contracts import raw_image_prompt

    cases = [json.loads(line) for line in a.benchmark_file.read_text().splitlines()]
    samples, temp, seed = (1 if a.scope in ("smoke", "focus") else 4), 0.7, 20261017
    if a.mixed_draws and a.scope != "pilot":
        parser.error("--mixed-draws requires --scope pilot")
    expected = {"smoke": 3, "pilot": 144, "full": 8296}.get(a.scope, len(cases))
    if a.scope == "focus":
        assert 1 <= len(cases) and a.equal_budget and a.crop_budget == 5
    assert len(cases) == len({c["uid"] for c in cases}) == expected
    a.out_dir.mkdir(parents=True, exist_ok=True)
    target = a.out_dir / f"traj_{tag}.jsonl"
    header_file = a.out_dir / f"header_{tag}.json"
    proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    native_schema = [tools.ZOOM_TOOL] if mode == "native" else None
    if a.family == "internvl":
        assert proc.image_processor.crop_to_patches and proc.image_processor.max_patches == 12
    script = Path(__file__).resolve().parent
    files = ["eval_cls12_4b.py", "cls12_answers.py", "benchmark_cases.py", "baseline_tools.py",
             "eval_caption_benchmark.py", "crop_geometry.py", "present.py", "ref/caption_v51.py",
             "ref/caption_v3.py", "code_grpo/caption_env.py", "code_grpo/caption_contracts.py"]
    crop_limit = budget if budget is not None else (native_budget if mode == "native" else 0)
    if budget is not None and budget > proto.MAX_CROPS:
        proto.MAX_CROPS = budget
    from eval_caption_benchmark import caption_system
    header = dict(tag=tag, model=str(model), family=a.family, scope=a.scope, mode=mode, samples=samples, temperature=temp, top_p=1.0,
                  seed_base=seed, n_questions=len(cases), benchmark_file=str(a.benchmark_file),
                  max_crops=crop_limit, max_context=MAX_LEN, max_generated=MAX_GENERATED,
                  system=caption_system(budget,equal_budget=a.equal_budget) if budget is not None else tool_system(tools,a.family) if native_schema else None,
                  prompt_suffixes=None if budget is not None else {k:prompt_suffix(mode,k,native_budget) for k in ("mcq","short")},
                  caption_first_user_head=proto.FIRST_USER_HEAD if budget is not None else None,
                  caption_first_user_tail=proto.FIRST_USER_TAIL if budget is not None else None,
                  caption_receipt_head=proto.RECEIPT_HEAD if budget is not None else None,
                  caption_receipt_tail=proto.RECEIPT_TAIL if budget is not None else None,
                  caption_final_suffix=proto.FINAL_SUFFIX if budget is not None else None,
                  chat_template=proc.chat_template or proc.tokenizer.chat_template, tools=native_schema,
                  sha256={"model_config":digest(model/"config.json"), "benchmark_file":digest(a.benchmark_file),
                          **{f:digest(script/f) for f in files}})
    if a.equal_budget:
        header.update(equal_budget=True, max_rounds=crop_limit+1, refusal_recovery_turns=1,
                      max_turn_tokens=MAX_GENERATED, min_crop_px=MIN_CROP_PX)
    if a.mixed_draws:
        header.update(samples=1, samples_by_benchmark={"mme_lite": 4})
    done = set()
    if target.exists():
        if json.loads(header_file.read_text()) != header:
            raise ValueError("Evaluation header differs from existing trajectories")
        with target.open() as stream:
            done = {(r["uid"], r["sample_idx"]) for r in map(json.loads, stream)}
    else:
        header_file.write_text(json.dumps(header, ensure_ascii=False, indent=2) + "\n")
    caption_env.MAX_CROPS = budget if budget is not None else 0
    limits = {"image": max(len(c["images"]) for c in cases) + crop_limit}
    if a.family == "internvl":
        limits["video"] = 0
    llm = LLM(model=str(model), trust_remote_code=True, dtype="bfloat16", gpu_memory_utilization=0.85,
              max_model_len=MAX_LEN, limit_mm_per_prompt=limits, seed=seed)
    t0, count = time.time(), 0
    rounds = crop_limit+1 if a.equal_budget else budget+1 if budget is not None else 2*native_budget+2 if mode=="native" else 1
    with target.open("a") as stream:
        for start in range(0, len(cases), a.chunk):
            states = []
            for case in cases[start:start+a.chunk]:
                num_draws = 1 if a.mixed_draws and case["benchmark"] != "mme_lite" else samples
                pending = [sample for sample in range(num_draws) if (case["uid"],sample) not in done]
                if not pending:
                    continue
                if budget is None:
                    template_state = Native(case,pending[0],mode,tools,a.family,budget=native_budget,equal_budget=a.equal_budget)
                    variants = [template_state.for_sample(sample) for sample in pending]
                else:
                    variants = [Trajectory(case,sample,caption_env.CropEnv(case["images"][0]),budget,equal_budget=a.equal_budget)
                                for sample in pending]
                for state in variants:
                    state.initial_prompt = None
                    states.append(state)
            first_prompts = {}
            for turn_idx in range(rounds+int(a.equal_budget)):
                live, prompts, settings = [], [], []
                for state in states:
                    if state.end:
                        continue
                    if turn_idx >= rounds and not state.budget_reply:
                        continue
                    try:
                        uid = state.case["uid"]
                        if not state.turns and uid in first_prompts:
                            text, request, n_tokens = first_prompts[uid]
                        else:
                            text, request, n_tokens = encode(state, proc, a.family, native_schema, raw_image_prompt)
                            if not state.turns:
                                first_prompts[uid] = text, request, n_tokens
                        if state.initial_prompt is None:
                            state.initial_prompt = text
                        limit = min(MAX_GENERATED-state.gen_tokens,MAX_LEN-n_tokens)
                        if limit < 64:
                            state.end = "budget_no_answer" if state.budget_reply else "overlong"
                            continue
                    except Exception as exc:
                        state.end, state.error = "error", f"prompt:{type(exc).__name__}:{exc}"
                        continue
                    state.prompt_tokens += n_tokens
                    live.append(state)
                    prompts.append(dict(request))
                    settings.append(SamplingParams(max_tokens=limit, temperature=temp,top_p=1.0,
                                                  seed=stable_seed(seed,state.case["uid"],state.sample,len(state.turns))))
                if not live:
                    break
                results = llm.generate(prompts, settings, use_tqdm=False)
                for state,item in zip(live,results,strict=True):
                    output = item.outputs[0]
                    if budget is None:
                        state.advance(output,proc.tokenizer)
                    else:
                        finish_turn(state,output,proc.tokenizer,budget)
            for state in states:
                stream.write(json.dumps(record(state,a.cell),ensure_ascii=False)+"\n")
                count += 1
            stream.flush()
            print(f"[{a.cell}] {min(start+a.chunk,len(cases))}/{len(cases)} q, {count} new samples, "
                  f"{time.time()-t0:.0f}s",flush=True)
    print("DONE",target,flush=True)


if __name__ == "__main__":
    main()
