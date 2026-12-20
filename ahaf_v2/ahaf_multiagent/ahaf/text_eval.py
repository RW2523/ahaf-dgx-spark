"""Template-free evaluators for free-text answers (no claim templates, no models).

`claims_from_text` turns an answer into sentence-level claims. `TextEvaluator` judges each sentence against the
raw passage text of the grounded context with one of three model-free families:

  number   every number in the sentence must occur in the context (else CONTRADICT); sentences without numbers
           fall back to content-word overlap
  entity   unseen numbers -> CONTRADICT; unseen capitalised names -> NO_COVERAGE; else content-word overlap
  overlap  share of the sentence's content words found in the context (>= threshold -> SUPPORT, else
           NO_COVERAGE); unseen numbers -> CONTRADICT

These are weak, lexical detectors. They are included so that AHAF can run on any RAG data out of the box and as a
floor against which validated detectors (MiniCheck, SummaC, NLI; see ahaf.detectors) are compared.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .agents import Evaluator
from .records import Claim, GroundedContext, Verdict

STOP = set("""a an the and or but if then than that this these those is are was were be been being to of in on at by
for with from as into about over after before under between it its it's their them they he she his her we our you
your i me my not no so such can could may might will would should do does did has have had also very more most
other some any each which who whom whose what when where why how there here all both one two three just only
""".split())
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")
_NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)")


def context_text(ctx: GroundedContext) -> str:
    parts = []
    for d in ctx.documents:
        parts.append(d.text or " ".join(f"{f.subject} {f.attribute} {f.value}" for f in d.facts))
    return "\n".join(parts)


def to_text(obj) -> str:
    """Flatten a structured source (dict / list, e.g. RAGTruth Data2txt JSON) into text."""
    if isinstance(obj, str):
        return obj
    return json.dumps(obj, ensure_ascii=False)


def claims_from_text(text: str, doc_id: str | None = None, keep_short: bool = False) -> list[Claim]:
    """Sentence-level claims. A sentence needs two words to count; with keep_short=True an answer that yields
    no sentence at all (a one-word answer such as "Paris.") becomes one claim instead of none, so that it is
    still checked rather than treated as content-free."""
    sents = [s.strip() for s in _SENT.split(text.strip()) if len(_WORD.findall(s)) >= 2]
    if keep_short and not sents and text.strip():
        sents = [text.strip()]
    return [Claim("answer", f"sentence {i}", s, doc_id) for i, s in enumerate(sents)]


def _numbers(s: str) -> set[str]:
    out = set()
    for m in _NUM.findall(s):
        neg = m.startswith("-")
        core = m.lstrip("-").replace("$", "").replace(",", "").rstrip("%")
        try:
            v = float(core)
        except ValueError:
            continue
        v = -v if neg else v
        out.add(str(int(v)) if v == int(v) else repr(v))
    return out


def _content(s: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(s) if w.lower() not in STOP and len(w) > 2]


@dataclass
class TextEvaluator(Evaluator):
    family: str = "overlap"
    overlap_threshold: float = 0.6

    def __post_init__(self):
        if self.family not in ("number", "entity", "overlap"):
            raise ValueError(f"unknown text evaluator family {self.family}")
        self._cache = (None, None, None, None)

    def _ctx(self, ctx: GroundedContext):
        if self._cache[0] is not ctx:
            t = context_text(ctx)
            low = t.lower()
            self._cache = (ctx, low, _numbers(t), set(_content(t)))
        return self._cache[1:]

    def check_claim(self, claim: Claim, ctx: GroundedContext) -> Verdict:
        low, nums, words = self._ctx(ctx)
        s = claim.value
        sn = _numbers(s)
        if sn and not sn <= nums:
            return Verdict.CONTRADICT
        if self.family == "number" and sn:
            return Verdict.SUPPORT
        if self.family == "entity":
            names = [n for n in _NAME.findall(s) if n.lower() not in STOP]
            if any(n.lower() not in low for n in names):
                return Verdict.NO_COVERAGE
        cw = _content(s)
        if not cw:
            return Verdict.SUPPORT if sn else Verdict.NO_COVERAGE
        share = sum(w in words for w in cw) / len(cw)
        return Verdict.SUPPORT if share >= self.overlap_threshold else Verdict.NO_COVERAGE

    def _citation_ok(self, claim: Claim, ctx: GroundedContext) -> bool:
        # A RAG answer is attributed to its single provided context; the citation holds if the sentence is supported.
        return self.check_claim(claim, ctx) is Verdict.SUPPORT
