"""Evaluator for answers written from a structured source (a JSON record), where word overlap with the raw JSON fails.

The record is flattened to fields. Each sentence of the answer is checked three ways:

  times    a clock time ("4:30 PM") must be one of the record's times, whatever notation either side uses
  fields   when a sentence names a field ("outdoor seating" for OutdoorSeating), the stated polarity must match a
           true/false/"no" value (else CONTRADICT); a field whose value is null gives NO_COVERAGE
  words    the remaining numbers and content words must occur in the record, with field names split into words

Nothing here is specific to one schema: field names are read from the record itself.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .agents import Evaluator
from .records import Claim, GroundedContext, Verdict
from .text_eval import STOP, _NUM, _WORD, _numbers, context_text

_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|[_\s]+")
_TIME12 = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s?m\b\.?", re.I)
_TIME24 = re.compile(r"\b(\d{1,2}):(\d{1,2})\b")
_NEG = re.compile(r"\b(no|not|n't|without|lacks?|lacking|unavailable|neither|nor|doesn't|don't|isn't|aren't|cannot|"
                  r"can't|unfortunately)\b", re.I)
_GENERIC = {"restaurant", "good", "business", "info", "attribut", "has", "for", "name", "review", "star", "date",
            "text", "type", "value", "id"}
_FALSE = {"false", "no", "none"}


def _stem(w: str) -> str:
    w = w.lower()
    for suf in ("ations", "ation", "ings", "ing", "ies", "es", "s", "ed", "e", "y"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def _times(text: str) -> set[int]:
    """Clock times as minutes after midnight."""
    out, rest = set(), text
    for m in _TIME12.finditer(text):
        h = int(m[1]) % 12 + (12 if m[3].lower() == "p" else 0)
        out.add(h * 60 + int(m[2] or 0))
        rest = rest.replace(m[0], " ")
    out |= {int(m[1]) * 60 + int(m[2]) for m in _TIME24.finditer(rest) if int(m[1]) < 25 and int(m[2]) < 60}
    low = text.lower()
    if "midnight" in low:
        out.add(0)
    if re.search(r"\bnoon\b", low):
        out.add(720)
    return out


def flatten(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, (*path, str(k)))
    elif isinstance(obj, list):
        for v in obj:
            yield from flatten(v, path)
    else:
        yield path, obj


@dataclass
class StructuredEvaluator(Evaluator):
    """Falls back to NO_COVERAGE for every claim when the source is not a JSON object or array."""
    family: str = "structured"
    overlap_threshold: float = 0.6

    def __post_init__(self):
        self._cache = (None, None)

    @staticmethod
    def parse(text: str):
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
        return obj if isinstance(obj, (dict, list)) else None

    def _record(self, ctx: GroundedContext):
        if self._cache[0] is ctx:
            return self._cache[1]
        obj = self.parse(context_text(ctx))
        rec = None
        if obj is not None:
            fields, words, nums, times = [], set(), set(), set()
            for path, v in flatten(obj):
                key = [_stem(w) for w in _CAMEL.split(path[-1]) if w] if path else []
                kw = {w for w in key if w not in _GENERIC and len(w) > 2}
                if not kw and path:                       # "WiFi" splits into two short parts: match it whole
                    whole = _stem(re.sub(r"[^A-Za-z]", "", path[-1]))
                    kw = {whole} if whole not in _GENERIC and len(whole) > 2 else set()
                words |= {_stem(w) for p in path for w in _CAMEL.split(p) if w}
                if v is None or isinstance(v, bool) or str(v).lower() in _FALSE:
                    if kw:
                        fields.append((kw, None if v is None else not (v is False or str(v).lower() in _FALSE)))
                    continue
                s = str(v)
                words |= {_stem(w) for w in _WORD.findall(s)}
                nums |= _numbers(s)
                times |= _times(s)
            # a field that also has a true or textual value elsewhere is not a gap
            rec = (fields, words, nums, {t % 1440 for t in times})
        self._cache = (ctx, rec)
        return rec

    def check_claim(self, claim: Claim, ctx: GroundedContext) -> Verdict:
        rec = self._record(ctx)
        if rec is None:
            return Verdict.NO_COVERAGE
        fields, words, nums, times = rec
        s = claim.value
        said = _times(s)
        if said and times and not {t % 1440 for t in said} <= times:
            return Verdict.CONTRADICT
        gap = False
        for clause in re.split(r"[,;]|\bbut\b|\bwhile\b|\balthough\b|\bhowever\b", s):
            cw = {_stem(w) for w in _WORD.findall(clause)}
            cw |= {_stem(w.replace("-", "")) for w in _WORD.findall(clause) if "-" in w}      # wi-fi = wifi
            neg = bool(_NEG.search(clause))
            for kw, val in fields:
                if not kw <= cw:
                    continue
                if val is None:
                    gap = True
                elif val == neg:                    # says yes to a false field, or no to a true one
                    return Verdict.CONTRADICT
        rest = _TIME24.sub(" ", _TIME12.sub(" ", s))
        sn = _numbers(rest)
        if sn and not sn <= nums:
            return Verdict.CONTRADICT
        if gap:
            return Verdict.NO_COVERAGE
        content = [_stem(w) for w in _WORD.findall(s) if w.lower() not in STOP and len(w) > 2]
        if not content:
            return Verdict.SUPPORT if (sn or said) else Verdict.NO_COVERAGE
        return (Verdict.SUPPORT if sum(w in words for w in content) / len(content) >= self.overlap_threshold
                else Verdict.NO_COVERAGE)

    def _citation_ok(self, claim: Claim, ctx: GroundedContext) -> bool:
        return self.check_claim(claim, ctx) is Verdict.SUPPORT
