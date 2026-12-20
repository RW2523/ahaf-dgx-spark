"""Do two answers to one question say the same thing? Used for the cross-model flag and for the choice of answer.

The original flag compares the sentences of two free-text answers as strings, so any difference in wording counts
as disagreement. `SameMeaning` first removes what both answers repeat from the question, then compares what is left:

  * numbers must not conflict;
  * the informative words of the shorter answer must be contained in the longer one (or overlap enough).

`entails(premise, hypothesis) -> probability` is optional. With it (an NLI model, or MiniCheck), a pair that the word
rule calls different is still the same when each answer, stated with the question, entails the other.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from .text_eval import STOP, _numbers

_TOK = re.compile(r"[a-z0-9][a-z0-9'-]*")
_MONTHS = {m[:3]: m for m in ("january february march april may june july august september october november "
                              "december").split()}
_WORDNUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def _stem(w: str) -> str:
    w = w.replace("'s", "").strip("'-")
    w = _MONTHS.get(w, w)
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def informative(answer: str, question: str = "") -> tuple[set, set]:
    """(words, numbers) of the answer that are not already in the question."""
    ql = question.lower()
    qw = {_stem(t) for t in _TOK.findall(ql)}
    text = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", answer.lower())
    text = " ".join(_WORDNUM.get(t, t) for t in text.split())
    words = {_stem(t) for t in _TOK.findall(text) if t not in STOP and not t[0].isdigit()}
    nums = _numbers(text) - _numbers(ql)
    return {w for w in words if w and w not in qw}, nums


@dataclass
class SameMeaning:
    min_containment: float = 0.6
    entails: Optional[Callable[[str, str], float]] = None
    entail_threshold: float = 0.5

    def __call__(self, a: str, b: str, question: str = "") -> bool:
        wa, na = informative(a, question)
        wb, nb = informative(b, question)
        if na and nb and not (na <= nb or nb <= na):
            return False
        if not wa and not wb:
            if na or nb:
                return bool(na & nb)
            return a.strip().lower().rstrip(".") == b.strip().lower().rstrip(".")
        if na and nb and (not wa or not wb):
            return True                     # one side is the bare number, and it is in the other
        if wa and wb:
            small = min(wa, wb, key=len)
            if len(wa & wb) / len(small) >= self.min_containment:
                return True
        if self.entails is not None:
            pa, pb = f"{question} {a}".strip(), f"{question} {b}".strip()
            return min(self.entails(pa, pb), self.entails(pb, pa)) >= self.entail_threshold
        return False


def disagree_shares(answers: dict, question: str, same) -> dict:
    """For each answer, the share of the other answers that say something else (0.0 when it stands alone)."""
    out = {}
    for m, a in answers.items():
        rest = [b for k, b in answers.items() if k != m]
        out[m] = sum(not same(a, b, question) for b in rest) / len(rest) if rest else 0.0
    return out
