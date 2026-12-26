"""Benchmark prompt and scoring support for the Class 1/2 runners."""
import re

from eval_answers import extract_answer
from baseline_tools import remaining_text


def question_parts(question, n_images):
    """Use explicit image markers when supplied, otherwise present all images before the question."""
    parts = re.split(r"(<image\s+\d+>)", question)
    markers = [int(parts[i][6:-1]) for i in range(1, len(parts), 2)]
    if not markers:
        return [None] * n_images + [question], list(range(n_images))
    if any(index < 1 or index > n_images for index in markers):
        raise ValueError(f"Invalid image references: {markers}, {n_images=}")
    unseen = [i for i in range(n_images) if i + 1 not in markers]
    return [None] * len(unseen) + [part if i % 2 == 0 else None for i, part in enumerate(parts)], [
        *unseen, *(i - 1 for i in markers)
    ]


def prompt_suffix(mode, kind, crops):
    form = "one option letter" if kind == "mcq" else "a short answer"
    example = "B" if kind == "mcq" else "blue"
    lead = {"answer": "Answer directly.", "direct": "Think step by step about the images.",
            "native": "You may zoom in on a region when it helps."}[mode]
    suffix = f"\n{lead} Give the final answer as {form} in <answer>...</answer>, e.g. <answer>{example}</answer>."
    return suffix + "\n" + remaining_text(crops) if mode == "native" else suffix


def score_case(text, row):
    if row.get("answer_kind", "mcq") == "mcq":
        pred, fmt = extract_answer(text)
        if pred and row.get("choices") and pred not in row["choices"]:
            pred = None
        return pred, fmt, int(pred is not None and pred == row["answer"])
    from code_grpo.reward_caption import judge

    text = text.rsplit("</think>", 1)[-1].strip()
    tagged = re.findall(r"<answer>\s*([^<>]+?)\s*</answer>", text, re.I)
    pred = tagged[-1] if tagged else (text if text and "\n" not in text and "<" not in text else None)
    return pred, int(bool(tagged)), int(judge("G4", pred, row["answer"], question=row["question"]))
