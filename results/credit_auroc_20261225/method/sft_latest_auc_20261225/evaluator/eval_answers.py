"""Extract explicit multiple-choice answers for Class 1/2 evaluation."""
import re

_TAGGED = re.compile(r"<answer>\s*\(?([A-Z])\)?\s*</answer>", re.I)
_BOXED = re.compile(r"\\boxed\{\s*\(?([A-Z])\)?\s*\}", re.I)
_LETTER_TAG = re.compile(r"<([A-Z])>[^<>]+</\1>", re.I)
_BARE = re.compile(r"\(?([A-Z])\)?[.!]?", re.I)
# Match affirmative declarations at the start of a line, with a complete letter token.
_DECLARED = re.compile(
    r"^\s*(?:the\s+)?(?:final\s+)?answer\s*(?:is\s+|:\s*)"
    r"(?:\*\*)?(?:option\s+)?\(?([A-Z])\)?(?:\*\*)?(?:[.!]|\s*$)",
    re.I | re.M,
)


def extract_answer(text):
    """Return (letter or None, whether the requested answer tag was used)."""
    # A reasoning trace can mention candidates or quote possible answer formats.
    text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("<think>"):
        return None, 0
    matches = _TAGGED.findall(text)
    if matches:
        return matches[-1].upper(), 1
    if re.search(r"<answer\b", text, re.I):
        return None, 0
    for pattern in (_BARE, _LETTER_TAG, _BOXED):
        match = pattern.fullmatch(text)
        if match:
            return match[1].upper(), 0
    matches = _DECLARED.findall(text)
    return (matches[-1].upper(), 0) if matches else (None, 0)
