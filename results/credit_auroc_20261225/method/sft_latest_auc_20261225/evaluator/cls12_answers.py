"""Strict and loose scoring for the Qwen 4B Class 1/2 work package."""
import re

_ANSWER = re.compile(r"<answer>\s*([^<>]*?)\s*</answer>", re.I | re.S)
_THINK = re.compile(r"<think>.*?</think>", re.I | re.S)
_LETTER = re.compile(r"([A-Z])", re.I | re.ASCII)
_TAGGED_OPTION = re.compile(r"\(\s*([A-Z])\s*\)\s*(.*)", re.I | re.S | re.ASCII)
_WRAPPER = re.compile(r"<([A-Z])>(?:[^<>]*</\1>)?", re.I | re.S | re.ASCII)
_NEGATIVE = re.compile(
    r"\b(?:do\s+not|don['’]t|not|never|avoid|exclude|reject|rule\s+out|incorrect|wrong)\b|"
    r"不要|不能|排除|不是|别选|不选", re.I
)
_SUFFIXES = (
    ("answer_declaration", r"\b(?:the\s+)?(?:final\s+)?answer\s*(?:is\s+|:\s*)(?:option\s+)?\(?([A-Z])\)?"),
    ("boxed_suffix", r"\\boxed\{\s*\(?([A-Z])\)?\s*\}"),
    ("option_suffix", r"\boption\s+\(?([A-Z])\)?"),
    ("parenthesized_suffix", r"\(\s*([A-Z])\s*\)"),
)


def visible_answer_text(text):
    text = _THINK.sub("", text or "")
    return re.split(r"<think>", text, maxsplit=1, flags=re.I)[0].strip()


def pick_letter(text, choices):
    match = _LETTER.fullmatch(text)
    if match and match[1].upper() in choices:
        return match[1].upper()
    return None


def extract_mcq(text, choices):
    """Return ((strict answer, rule), (loose answer, rule))."""
    missing = (None, "none")
    text = visible_answer_text(text)
    tags = _ANSWER.findall(text)
    if tags:
        letter = pick_letter(tags[-1].strip(), choices)
        if letter:
            result = (letter, "answer_tag_letter")
            return result, result
        wrapped = _TAGGED_OPTION.fullmatch(tags[-1].strip())
        if wrapped and wrapped[1].upper() in choices and not _NEGATIVE.search(wrapped[2]):
            return missing, (wrapped[1].upper(), "answer_tag_option_text")
        return missing, missing
    letter = pick_letter(text, choices)
    if letter:
        return missing, (letter, "standalone_letter")
    wrapped = _WRAPPER.fullmatch(text)
    if wrapped and wrapped[1].upper() in choices:
        return missing, (wrapped[1].upper(), "letter_tag")
    for rule, pattern in _SUFFIXES:
        match = re.search(pattern + r"[\s*]*[.!。]?[\s*]*\Z", text, flags=re.I)
        if not match or match[1].upper() not in choices:
            continue
        clause = re.split(r"[,;，；.!?。！？\n]", text[:match.start()])[-1]
        if not _NEGATIVE.search(clause):
            return missing, (match[1].upper(), rule)
    return missing, missing


def extract_short(text):
    text = visible_answer_text(text)
    tags = _ANSWER.findall(text)
    missing = (None, "none")
    if tags:
        answer = tags[-1].strip()
        result = (answer, "answer_tag_short") if answer else missing
        return result, result
    if text and "\n" not in text and "<" not in text:
        return missing, (text, "standalone_short")
    return missing, missing


def score(text, case):
    if case["answer_kind"] == "mcq":
        strict, loose = extract_mcq(text, case["choices"])
        correct = lambda answer: int(answer == case["answer"])
    else:
        from code_grpo.reward_caption import judge

        strict, loose = extract_short(text)
        def correct(answer):
            if answer is None:
                return 0
            gold = case["answer"]
            if " ".join(answer.casefold().split()) == " ".join(gold.casefold().split()):
                return 1
            return int(judge("G4", answer, gold, question=case["question"]))

    return {name: {"answer": answer, "rule": rule, "correct": correct(answer)}
            for name, (answer, rule) in (("strict", strict), ("loose", loose))}


if __name__ == "__main__":
    cases = [
        ("不要选 C", None, None), ("Do not choose option C.", None, None),
        ("C is wrong, the answer is B", None, "B"), ("", None, None),
        ("<think><answer>C</answer></think><answer>B</answer>", "B", "B"),
        ("<answer>A</answer>\n<answer>C</answer>", "C", "C"),
        ("<answer>(B) text</answer>", None, "B"), ("<C>", None, "C"),
        ("<B>some text</B>", None, "B"), ("A", None, "A"),
        ("The details indicate the answer (B).", None, "B"), ("option C", None, "C"),
        (r"so the result is \boxed{A}", None, "A"),
        ("<think>option B", None, None), ("Not (B).", None, None),
    ]
    for text, strict, loose in cases:
        a, b = extract_mcq(text, "ABC")
        assert (a[0], b[0]) == (strict, loose), (text, a, b)
    assert score("<answer>The</answer>", {"answer_kind":"short","answer":"The","question":"What word?"})["strict"]["correct"]
    print(f"PASS {len(cases)} MCQ extraction cases and 1 short-answer case")
