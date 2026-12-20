"""Stage 2 risk classification with a trained classifier in place of a ten-word list.

`LinearRiskModel` is a logistic regression over words and word pairs, stored as a JSON table, so it runs without any
machine-learning package. It is trained on public medical, legal and financial questions against general questions
(ahaf_eval/risk_train.py). `ClassifierContextValidator` keeps both older safeguards: a declared high risk and the
keyword list still classify a request as high on their own, so the classifier can only raise a request's class.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .grounding import ContextValidator
from .records import Request

DEFAULT_MODEL = Path(__file__).with_name("risk_model.json")
_TOK = re.compile(r"[a-z][a-z'-]+")


def features(text: str) -> set[str]:
    t = _TOK.findall(text.lower())
    return set(t) | {f"{a} {b}" for a, b in zip(t, t[1:])}


@dataclass
class LinearRiskModel:
    weights: dict
    intercept: float
    threshold: float = 0.5
    meta: dict = field(default_factory=dict)

    def probability(self, text: str) -> float:
        f = [x for x in features(text) if x in self.weights]
        # idf-weighted, length-normalised presence features; the idf is already folded into the stored weight
        norm = math.sqrt(sum(self.weights[x][1] ** 2 for x in f)) or 1.0
        z = self.intercept + sum(self.weights[x][0] * self.weights[x][1] for x in f) / norm
        return 1 / (1 + math.exp(-max(-700.0, min(700.0, z))))

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL) -> "LinearRiskModel":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class ClassifierContextValidator(ContextValidator):
    """`model` is any object with `probability(text)` and `threshold`."""
    model: Optional[object] = None

    def __post_init__(self):
        if self.model is None:
            self.model = LinearRiskModel.load()

    def classify_risk(self, req: Request) -> str:
        if super().classify_risk(req) == "high":
            return "high"
        if self.model.probability(req.query) >= self.model.threshold:
            return "high"
        return req.declared_risk
