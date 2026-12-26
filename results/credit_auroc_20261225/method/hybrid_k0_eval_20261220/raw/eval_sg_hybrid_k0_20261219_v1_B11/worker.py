"""Roll native and caption episodes through the frozen evaluator with continuous batching."""
import argparse
import fcntl
import json
from time import monotonic

from suite import (
    BUDGETS, MAX_CONTEXT, MAX_ROUNDS, MODELS, NATIVE_MODELS, INTERNVL_MODELS, ROOT, SEED, TEMPERATURE, TOP_P,
    cell_for, load_cases, original_views, read_json, verify_row, write_json,
)

import baseline_tools as tools
from eval_cls12_4b import MAX_GENERATED, MAX_LEN, Native, Trajectory, encode, finish_turn, record
from traj_utils import stable_seed
from budget_adapter import advance, check_receipt
from present import proto


def recorded_uids(path, cases, expected, model, condition, run_id):
    done = set()
    if not path.exists():
        return done
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            row = json.loads(line)
            uid = row["uid"]
            if uid in done or uid not in expected:
                raise ValueError(f"Unexpected or duplicate row in {path}: {uid}")
            verify_row(row, cases[uid], model, condition, run_id)
            done.add(uid)
    return done


def run_task(task, cases, processor, engine, window, folder, run_id):
    from code_grpo import caption_env
    from code_grpo.caption_contracts import raw_image_prompt
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    model, condition = task["model"], task["condition"]
    budget = BUDGETS[condition]
    cell = cell_for(model, condition)
    native = model in NATIVE_MODELS
    family = "internvl" if model in INTERNVL_MODELS else "qwen"
    mode = "native" if budget else "answer"
    schema = [tools.ZOOM_TOOL] if native and budget else None
    caption_env.MAX_CROPS = budget
    proto.MAX_CROPS = budget
    target = folder / "trajectories.jsonl"
    expected = set(task["uids"])
    done = recorded_uids(target, cases, expected, model, condition, run_id)
    previous_rows = len(done)
    pending = iter(uid for uid in task["uids"] if uid not in done)
    active = {}
    sequence = 0
    started = monotonic()

    def submit(state, snapshot=None):
        nonlocal sequence
        text, request, prompt_length = encode(state, processor, family, schema, raw_image_prompt)
        if state.initial_prompt is None:
            state.initial_prompt = text
        if not check_receipt(state,snapshot,prompt_length):return
        max_tokens = min(MAX_GENERATED, MAX_LEN-prompt_length)
        if max_tokens < 64:
            state.end = "budget_no_answer" if state.budget_reply else "overlong"
            return
        state.prompt_tokens += prompt_length
        settings = SamplingParams(
            max_tokens=max_tokens, temperature=TEMPERATURE, top_p=TOP_P,
            seed=stable_seed(SEED, state.case["uid"], 0, len(state.turns)),
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        # Each request owns its image list while the episode may append new crops.
        request["multi_modal_data"] = {"image": list(request["multi_modal_data"]["image"])}
        request_id = f"{task['name']}-{sequence}"
        sequence += 1
        engine.add_request(request_id, request, settings)
        active[request_id] = (state,prompt_length)

    def persist(state, stream):
        row = record(state, cell) | {"run_id": run_id, "model_id": model, "condition": condition}
        uid = row["uid"]
        verify_row(row, cases[uid], model, condition, run_id)
        if uid in done:
            raise ValueError(f"Duplicate output: {uid}")
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        done.add(uid)
        if len(done) % 16 == 0 or done == expected:
            print(f"PROGRESS {task['name']} {len(done)}/{len(expected)}", flush=True)

    print(f"START {task['name']} {len(done)}/{len(expected)} window={window}", flush=True)
    with target.open("a", buffering=1) as stream:
        while True:
            while len(active) < window and not (ROOT / "stop_dispatch").exists():
                uid = next(pending, None)
                if uid is None:
                    break
                case = cases[uid]
                if native:
                    state = Native(case, 0, mode, tools, family, budget=budget, equal_budget=bool(budget))
                else:
                    state = Trajectory(case, 0, caption_env.CropEnv(case["images"][0]), budget, equal_budget=True)
                state.initial_prompt = None
                submit(state)
                if state.end:
                    persist(state, stream)
            if not active:
                break
            for result in engine.step():
                if not result.finished:
                    continue
                state,prompt_length = active.pop(result.request_id)
                snap=advance(state,result.outputs[0],processor.tokenizer,budget,prompt_length)
                if not state.end:
                    submit(state,snap)
                    if not state.end:continue
                persist(state,stream)
    write_json(folder / "summary.json", {
        "complete": done == expected, "rows": len(done), "expected": len(expected),
        "new_rows": len(done)-previous_rows, "seconds": monotonic()-started, "window": window,
    })


def main(model_id, window):
    from transformers import AutoProcessor
    from vllm import LLM

    cases = load_cases()
    max_images = max(original_views(case, model_id) for case in cases.values())
    plan = read_json(ROOT / "plan.json")
    provenance = read_json(ROOT / "run_provenance.json")
    model = str(MODELS[model_id])
    if (plan["models"][model_id] != model or provenance["models"][model_id]["path"] != model
            or MAX_GENERATED != plan["max_generated_per_turn"] or MAX_LEN != MAX_CONTEXT or tools.BBOX_SCALE != 1000
            or provenance["engine"]["image_limits"][model_id] != max_images + max(BUDGETS.values())):
        raise ValueError("Worker model or context differs from the frozen settings")
    print(f"PROTOCOL {model_id} max_presented={max_images} image_limit={max_images+max(BUDGETS.values())}", flush=True)
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    if model_id in INTERNVL_MODELS:
        assert processor.image_processor.crop_to_patches and processor.image_processor.max_patches == 12
    llm = LLM(model=model, trust_remote_code=True, dtype="bfloat16", enable_prefix_caching=True, tensor_parallel_size=1,
              gpu_memory_utilization=0.85, max_model_len=MAX_LEN, seed=SEED,
              max_num_seqs=32, max_num_batched_tokens=16384, mm_processor_cache_gb=0,
              limit_mm_per_prompt={"image": max_images+max(BUDGETS.values()), **({"video": 0} if model_id in INTERNVL_MODELS else {})})
    tasks = [task for task in plan["tasks"] if task["model"] == model_id]
    while not (ROOT / "stop_dispatch").exists():
        for task in tasks:
            folder = ROOT / "tasks" / task["name"]
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                summary = folder / "summary.json"
                if summary.exists() and read_json(summary)["complete"]:
                    continue
                run_task(task, cases, processor, llm.llm_engine, window, folder, provenance["run_id"])
                break
        else:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--window", type=int, required=True)
    args = parser.parse_args()
    main(args.model, args.window)
