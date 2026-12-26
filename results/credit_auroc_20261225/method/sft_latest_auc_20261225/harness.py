"""Standalone caption-v5.1 six-turn harness. One switch only changes visual history."""

import sys
from pathlib import Path
from history import project

D = Path(__file__).resolve().parent
ARCHIVE = D
sys.path.insert(0, str(ARCHIVE / "evaluator"))
from eval_cls12_4b import (
    Trajectory,
    encode,
    finish_turn,
    record,
    MAX_LEN,
)
from code_grpo import caption_env
from code_grpo.caption_contracts import raw_image_prompt
from traj_utils import stable_seed

BUDGET = 5


def start(case):
    caption_env.MAX_CROPS = BUDGET
    st = Trajectory(
        case, 0, caption_env.CropEnv(case["images"][0]), BUDGET, equal_budget=True
    )
    st.initial_prompt = None
    return st


def prepare(st, proc, mode):
    masked, keep = project(st, mode)
    text, request, n = encode(masked, proc, "qwen", None, raw_image_prompt)
    imgs = request["multi_modal_data"]["image"]
    assert (
        len(keep) == len(imgs) == request["prompt_token_ids"].count(proc.image_token_id)
    )
    assert all(im is st.images[k] for im, k in zip(imgs, keep))
    return text, request, n, keep


def advance(st, out, proc):
    if st.end or len(st.turns) > BUDGET:
        raise ValueError("episode already ended")
    finish_turn(st, out, proc.tokenizer, BUDGET)
    # The archived B5 worker sometimes allows a seventh reply after a denied
    # request. Here both arms stop at six. Never turn a denied call into a crop.
    if not st.end and len(st.turns) == BUDGET + 1:
        st.end = "budget_no_answer" if st.budget_reply else "round_limit"


def run(case, processor, generate, mode):
    """generate(request,seed,cap) returns a vLLM CompletionOutput or equivalent."""
    st = start(case)
    while not st.end:
        text, request, n, keep = prepare(st, processor, mode)
        if st.initial_prompt is None:
            st.initial_prompt = text
        # Allow the remaining engine context. No separate completion quota.
        cap = MAX_LEN - n
        if cap <= 0:
            st.end = "overlong"
            break
        seed = stable_seed(20261017, case["uid"], 0, len(st.turns))
        output = generate(request, seed, cap)
        st.prompt_tokens += n
        advance(st, output, processor)
        st.turns[-1].update(
            input_indices=list(keep),
            prompt_length=n,
            seed=seed,
            remaining_context=cap,
            n_tokens=len(output.token_ids),
        )
    return dict(record(st, "v51_6_" + mode), history_mode=mode)


def run_vllm(case, processor, llm, mode):
    """Use an already loaded engine. No model is created by this module."""
    from vllm import SamplingParams

    def generate(req, seed, cap):
        params = SamplingParams(temperature=0.7, top_p=1.0, seed=seed, max_tokens=cap)
        return llm.generate([req], sampling_params=params, use_tqdm=False)[0].outputs[0]

    return run(case, processor, generate, mode)
