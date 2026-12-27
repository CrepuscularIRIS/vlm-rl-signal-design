"""formal_v1 GRPO rule judge v2 (11-09; FINAL_SELECTION_PLAN scorer_requirements). No judge model.

Per trajectory: exactly one <answer>...</answer> in the generated text, else 0 (category none). reward_model carries
ground_truth, group, options_json (lettered options parsed from "Choices:\\n(A) ...") and question.
  letter options (non-G2): a bare letter answer is mapped to its option text first.
  G2 (letter gold): answer letter == gold letter.
  G1 (DeepEyes V*, sentence gold), first matching rule:
    yes/no gold      -> the answer's first word equals the gold's first word (yes / no);
    "X or Y" question -> exactly one of X, Y is in the gold; the answer must contain it and not the other;
    colour question  -> the set of colour words in the answer equals the set in the gold (order ignored);
    otherwise        -> full normalized equality, or: content words of the answer minus question words, equal (as a
                        set, light plural folding) to the content words of the gold minus question words, non-empty.
    (v1 accepted any substring of the gold, e.g. "color" or "r" for "The color of the car is red.")
  G3 / G4: normalized exact match after removing a fixed list of quantifier phrases ("a bunch of", "a pair of" ...);
           order is ignored only for colour-list questions ("what colors ..."). No fuzzy / substring matching.
normalize: lowercase; drop punctuation; drop a/an/the; number words zero..twenty -> digits; '19.0' -> '19';
           thousands commas removed.
Raw answers go to CAPTION_PILOT_ANSWER_LOG (one line per trajectory, in batch order = CAPTION_ROLLOUT_LOG order).
"""
import json
import os
import re

REWARD_NAME = "fv1_rule_v2"
REWARD_TYPE = "batch"
_ANS = re.compile(r"<answer>(.*?)</answer>", re.S)
_LETTER = re.compile(r"^\(?([A-J])\)?\.?$")
_NUMW = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                          "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_STOP = set("is are was were be been being of in on at to it its this that these those there here what which who whom whose "
            "how does do did color colour colors colours image picture photo shown visible can you see side".split())
_COLORS = set("red orange yellow green blue purple violet pink brown black white gray grey silver gold golden beige tan "
              "navy maroon teal turquoise cyan magenta light dark".split())
_QUANT = ("a bunch of", "bunch of", "a pair of", "pair of", "a piece of", "piece of", "a lot of", "lots of", "a few", "some")
_CALL = [0]


def norm(s: str) -> str:
    s = s.lower().replace(",", "") if re.search(r"\d,\d", s) else s.lower()
    s = re.sub(r"[^\w\s.]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    toks = []
    for t in s.split():
        if t in ("a", "an", "the"):
            continue
        t = _NUMW.get(t, t)
        if re.fullmatch(r"\d+\.0+", t):
            t = t.split(".")[0]
        toks.append(t)
    return " ".join(toks)


def _sing(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def _content(s: str) -> set:
    return {_sing(t) for t in norm(s).split() if t not in _STOP and t != "and"}


def _strip_quant(s: str) -> str:
    s = " " + s + " "
    for q in _QUANT:
        s = s.replace(" " + q + " ", " ")
    return " ".join(s.split())


def _alternatives(q: str):
    m = re.search(r"\b(\w+)\s+or\s+(\w+)\b", norm(q))
    return (m.group(1), m.group(2)) if m else None


def judge_g1(a: str, g: str, q: str) -> float:
    na, ng = norm(a), norm(g)
    if not na:
        return 0.0
    first = ng.split()[0] if ng else ""
    if first in ("yes", "no"):
        return float(na.split()[0] == first)
    ta, tg = set(na.split()), set(ng.split())
    alt = _alternatives(q) if q else None
    if alt and alt[0] != alt[1] and ((alt[0] in tg) != (alt[1] in tg)):
        want, other = (alt[0], alt[1]) if alt[0] in tg else (alt[1], alt[0])
        return float(want in ta and other not in ta)
    if q and re.search(r"\bcolou?rs?\b", q.lower()):
        cg, ca = tg & _COLORS, ta & _COLORS
        if cg:
            return float(ca == cg)
    if na == ng:
        return 1.0
    qc = _content(q) if q else set()
    A, G = _content(a) - qc, _content(g) - qc
    return float(bool(A) and A == G)


def judge(group: str, answer, gold: str, options=None, question: str = "") -> float:
    if answer is None:
        return 0.0
    a, g = answer.strip(), str(gold).strip()
    if options and group != "G2":
        m = _LETTER.match(a.upper())
        if m and m.group(1) in options:
            a = options[m.group(1)]
    if group == "G2":
        m = _LETTER.match(a.upper())
        return float(bool(m) and m.group(1) == g.upper())
    if group == "G1":
        return judge_g1(a, g, question)
    na, ng = _strip_quant(norm(a)), _strip_quant(norm(g))
    if question and re.search(r"\bcolou?rs\b", question.lower()):
        sa, sg = set(na.split()) - {"and"}, set(ng.split()) - {"and"}
        return float(bool(sa) and sa == sg)
    return float(bool(na) and na == ng)


def category(answer):
    if answer is None:
        return "none"
    a = answer.strip()
    if not a:
        return "empty"
    if a.upper() == "UNCLEAR":
        return "unclear"
    return "letter" if _LETTER.match(a.upper()) else "text"


def compute_score(reward_inputs: list) -> list:
    _CALL[0] += 1
    out, log = [], os.environ.get("CAPTION_PILOT_ANSWER_LOG")
    lines = []
    for k, item in enumerate(reward_inputs):
        gold = item.get("ground_truth", item.get("reward_model", {}))
        d = gold if isinstance(gold, dict) else {}
        group, g = d.get("group", ""), d.get("ground_truth", gold if not d else "")
        m = _ANS.findall(item.get("response", ""))
        ans = m[0] if len(m) == 1 else None
        opts = json.loads(d.get("options_json") or "{}")
        s = judge(group, ans, g, opts, d.get("question", ""))
        out.append(s)
        lines.append(json.dumps({"call": _CALL[0], "k": k, "group": group, "gold": str(g)[:300],
                                 "answer": None if ans is None else ans[:300], "category": category(ans),
                                 "answer_words": len(ans.split()) if ans else 0, "score": s}, ensure_ascii=False))
    if log:
        with open(log, "a") as fh:
            fh.write("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    J = judge
    assert J("G2", "d", "D") == 1 and J("G2", "(B)", "D") == 0 and J("G2", "Option D", "D") == 0
    assert J("G3", "19.0", "19") == 1 and J("G3", "The Fire Escape.", "fire escape") == 1
    assert J("G4", "Five", "five") == 1 and J("G4", "5", "five") == 1 and J("G4", "six", "five") == 0
    q = "What is the color of the car?"
    assert J("G1", "red", "The color of the car is red.", None, q) == 1
    assert J("G1", "color", "The color of the car is red.", None, q) == 0  # v1 gave 1
    assert J("G1", "r", "The color of the car is red.", None, q) == 0  # v1 gave 1
    assert J("G1", "blue", "The color of the car is red.", None, q) == 0
    assert J("G1", "No.", "No, the clock is not on the left side of the bottle.", None, "Is the clock on the left?") == 1
    assert J("G1", "Yes", "No, the clock is not on the left.", None, "Is the clock on the left?") == 0
    q2 = "Is the dog to the left or right of the bottle?"
    assert J("G1", "left", "The dog is to the left of the bottle.", None, q2) == 1
    assert J("G1", "Right", "The dog is to the left of the bottle.", None, q2) == 0
    assert J("G1", "left or right", "The dog is to the left of the bottle.", None, q2) == 0
    q3 = "What is the man holding?"
    assert J("G1", "an umbrella", "The man is holding an umbrella.", None, q3) == 1
    assert J("G1", "man", "The man is holding an umbrella.", None, q3) == 0
    assert J("G1", "", "The car is red.", None, q) == 0
    assert J("G4", "a bunch of keys", "keys", None, "What is on the table?") == 1
    assert J("G4", "white and blue", "blue and white", None, "What colors is the sign?") == 1
    assert J("G4", "white and blue", "blue and white", None, "What is written on the sign?") == 0
    assert J("G4", "yellow-green", "chartreuse") == 0 and J("G4", "talking on the phone", "On the phone") == 0
    o = {"A": "2", "B": "1", "C": "4", "D": "5", "E": "10"}
    assert J("G3", "E", "10", o) == 1 and J("G3", "(E)", "10", o) == 1 and J("G3", "A", "10", o) == 0
    assert J("G3", "10", "10", o) == 1 and J("G3", "E", "10") == 0
    assert J("G3", "A", "Saint Kitts and Nevis", {"A": "Saint Kitts and Nevis", "B": "Tonga"}) == 1
    assert J("G3", None, "19") == 0 and category(None) == "none" and category("UNCLEAR") == "unclear"
    assert category("C") == "letter" and category("fire escape") == "text" and norm("1,234 apples") == "1234 apples"
    print("fv1_rule_v2 self-check OK")
