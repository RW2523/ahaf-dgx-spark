"""Refusal ("I cannot answer this from the context") as a first-class outcome of the AHAF flow.

In the original flow a refusal is scored like any other answer. It shares no content with the sources, so a
claim-level evaluator reports it as unsupported and the gate blocks it, while a fluent answer assembled from the
sources' own words passes. With an `AbstentionDetector` set in `AHAFConfig.abstention_detector`:

  * a refusal is recognised at stage 4, recorded in the ledger, and never scored;
  * when at least `AHAFConfig.abstention_rule` generators refuse, the pipeline releases the refusal
    (`Status.RELEASED_ABSTENTION`) instead of an answer: a refusal by one model is evidence that the sources
    may not hold the answer, which no evaluator of a single answer can see;
  * below that number the refusing responses are left out of selection and flagged as disagreement.

The rule can depend on the risk class that stage 2 gave the request. A mapping such as `RISK_BASED_RULE`
({"high": "one", "default": 2}) releases the refusal on a single refusing generator for a high-risk request and
asks for two on any other: one refusal is the safest rule but withholds answers that the other generators had
right, so it is kept for the requests where a wrong answer costs most.

The default detector is a list of refusal phrasings. Any object with `is_abstention(text) -> bool` can replace it
(for example a classifier), and the generator prompt should ask for one fixed refusal sentence.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

DEFAULT_PATTERNS = (
    r"cannot answer|can't answer|can not answer|unable to answer|unanswerable|not enough information",
    r"cannot be (determined|answered)",
    r"(does not|doesn't|did not|didn't) (contain|mention|provide|specify|say|state|include|give|indicate|address)",
    r"(is|are|was|were) not (mentioned|provided|specified|stated|given|addressed|indicated)",
    r"no (information|mention|answer|indication)",
    r"cannot verify|can't verify|there is no [^.]* mentioned",
)


@dataclass
class AbstentionDetector:
    """Phrase-based refusal detector. `max_words` keeps a long answer that mentions a gap in passing from
    being read as a refusal; an empty answer counts as a refusal."""
    patterns: tuple = DEFAULT_PATTERNS
    max_words: int = 60

    def __post_init__(self) -> None:
        self._re = re.compile("|".join(f"(?:{p})" for p in self.patterns), re.I)

    def is_abstention(self, text: str) -> bool:
        text = (text or "").strip()
        if not text:
            return True
        return len(text.split()) <= self.max_words and bool(self._re.search(text))


FLAG_INSTRUCTION = ('Reply with JSON only: {"answerable": true or false, "answer": "one short sentence"}. Set answerable '
                    "to false when the context does not contain the answer.")


def parse_flagged_answer(text: str) -> tuple[str, bool | None]:
    """(answer, refused) from a generator told to follow FLAG_INSTRUCTION. `refused` is None when the reply is not the
    requested JSON, so the caller can fall back to a phrase detector. A generator sets Response.abstained from it."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            d = json.loads(m[0])
        except json.JSONDecodeError:
            return text, None
        if isinstance(d, dict) and isinstance(d.get("answerable"), bool):
            return str(d.get("answer") or ""), not d["answerable"]
    return text, None


# One refusal is enough for a high-risk request; any other request needs two.
RISK_BASED_RULE = MappingProxyType({"high": "one", "default": 2})


def rule_for_risk(rule, risk_class: str | None = None):
    """The rule that applies to a request of the given stage 2 risk class. A plain rule applies to every request.
    A mapping is read by risk class and falls back to its "default" entry, which it must have."""
    if not isinstance(rule, Mapping):
        return rule
    if "default" not in rule:
        raise ValueError('a risk-based abstention rule needs a "default" entry')
    for key in rule:
        if not isinstance(key, str):
            raise ValueError(f"risk class {key!r} in an abstention rule is not a string")
    return rule.get(risk_class, rule["default"])


def validate_rule(rule, n: int) -> None:
    """Raise ValueError when the rule, or any entry of a risk-based rule, cannot be applied to n generators."""
    if isinstance(rule, Mapping):
        rule_for_risk(rule)
        for entry in rule.values():
            if isinstance(entry, Mapping):
                raise ValueError("a risk-based abstention rule cannot contain another mapping")
            required_abstentions(entry, n)
    else:
        required_abstentions(rule, n)


def required_abstentions(rule, n: int, risk_class: str | None = None) -> int:
    """Number of refusing generators at which the refusal is released: 'one', 'majority', 'all', an integer,
    or a mapping from risk class to one of those (see `rule_for_risk`)."""
    rule = rule_for_risk(rule, risk_class)
    if isinstance(rule, bool):
        raise ValueError(f"unknown abstention rule {rule!r}")
    if isinstance(rule, int):
        if not 1 <= rule <= n:
            raise ValueError(f"abstention rule {rule} outside 1..{n}")
        return rule
    try:
        return {"one": 1, "majority": n // 2 + 1, "all": n}[rule]
    except KeyError:
        raise ValueError(f"unknown abstention rule {rule!r}") from None
