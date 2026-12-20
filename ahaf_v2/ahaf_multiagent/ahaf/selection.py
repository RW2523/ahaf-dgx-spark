"""Stage 5 choice of the forwarded answer.

The original rule forwards the answer with the lowest score. With n candidates that favours whichever answer the
detector misjudged most, and the effect grows with n: if a detector passes an unacceptable answer with probability b,
at least one of n such answers passes with probability 1 - (1 - b)^n. Ties go to the first model in the list.

`SelectionPolicy` separates the two questions. The score decides which answers may be released; among those, the
answer of the most reliable model is forwarded, where `reliability` is measured on labelled requests (higher is
better). `min_agreement` asks that at least that many generators, the author included, give the answer in meaning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SelectionPolicy:
    reliability: dict = field(default_factory=dict)      # model id -> measured share of acceptable answers
    min_agreement: int = 1

    def __post_init__(self):
        if self.min_agreement < 1:
            raise ValueError("min_agreement must be at least 1")

    def choose(self, order: list, scores: dict, limit: float, blocked: Optional[set] = None,
               support: Optional[dict] = None) -> str:
        """`order`: model ids; `scores`: model -> aggregated score; `blocked`: models whose answer may not be
        released whatever its score; `support`: model -> generators giving the same answer (itself included)."""
        blocked, support = blocked or set(), support or {}
        ok = [m for m in order if scores[m] <= limit and m not in blocked
              and support.get(m, 1) >= self.min_agreement]
        if not ok:                                       # nothing may be released: forward the best for the record
            free = [m for m in order if m not in blocked] or order
            return min(free, key=lambda m: (scores[m], order.index(m)))
        return min(ok, key=lambda m: (-self.reliability.get(m, 0.0), scores[m], order.index(m)))
