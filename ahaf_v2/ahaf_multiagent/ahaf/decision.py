"""Stage 5 decision model: one model reads the evidence and decides, in place of a fitted fusion of detectors.

The fused check of version 3 needs labelled requests to fit a release limit, and that limit did not transfer to a new
kind of document (target 10% hallucinated among released answers, measured 20.6% on RepLiQA). A `DecisionModel` needs no
fit. It takes the risks that a decision model reports for two yes/no questions about the same evidence,

  * request level: does the context state the answer to exactly this question?
  * answer level:  does the context state that this proposed answer answers exactly this question?

combines them, and releases an answer whose combined risk is below the model's own midpoint (50 of 100). The stricter
limits for higher risk classes are plain numbers on the same scale, set by policy and not fitted.

It is used through the same switch as a fusion model, `AHAFConfig(fusion=DecisionModel(...))`, with one
`QuestionEvaluator` per family, so selection, the limit by risk class and the ledger records work unchanged.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

ANSWER, QUESTION = "decision-answer", "decision-question"
QUESTION_INSTRUCTIONS = ("Does the context state the answer to exactly this question? Every name, date, place and "
                         "condition in the question must match the context.")
ANSWER_INSTRUCTIONS = ("Does the context state that the proposed answer is the answer to exactly this question? Every "
                       "name, date, place and condition in the question must match the context.")


@dataclass(frozen=True)
class DecisionModel:
    """`families`: the evaluator families whose risks are combined. `combine`: "mean" of the risks, or "max", under
    which every question must pass on its own. `limits`: risk class -> largest combined risk (0-100) that is released."""
    families: tuple = (ANSWER, QUESTION)
    combine: str = "mean"
    limits: dict = field(default_factory=lambda: {"default": 50.0})
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "families", tuple(self.families))
        if not self.families:
            raise ValueError("a decision model needs at least one evaluator family")
        if self.combine not in ("mean", "max"):
            raise ValueError(f"unknown way to combine risks: {self.combine!r}")
        if "default" not in self.limits:
            raise ValueError('decision limits need a "default" entry')
        if any(not 0.0 <= v <= 100.0 for v in self.limits.values()):
            raise ValueError("decision limits must lie in [0, 100]")

    def limit(self, risk_class: Optional[str] = None) -> float:
        return self.limits.get(risk_class, self.limits["default"])

    def probability(self, risks: dict, group: Optional[dict] = None) -> float:
        """`risks`: family -> risk in [0, 1]. A missing family raises: a silent default would hide a dead detector.
        `group` (refusals, disagreement) is accepted for the fusion interface and not used."""
        vals = []
        for name in self.families:
            if name not in risks:
                raise ValueError(f"decision model needs a score from evaluator family {name!r}")
            r = float(risks[name])
            if not 0.0 <= r <= 1.0:
                raise ValueError(f"risk {r} from {name!r} is outside [0, 1]")
            vals.append(r)
        return max(vals) if self.combine == "max" else sum(vals) / len(vals)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "DecisionModel":
        return cls(**json.loads(text))


def nemotron_decision_scorers(model: str = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", device=0,
                              pipe: Optional[Callable] = None) -> dict:
    """Scorers for the two families from NVIDIA Nemotron 3.5 Decision (an 8B model that scores yes/no questions about
    supplied evidence in one forward pass and writes no text). Needs transformers >= 5.23 and a GPU; `pipe` injects a
    callable(request) -> answers, or a test double. Returns {family: scorer(context, question, answer) -> risk}.
    The model card states that its confidence is not a calibrated probability of correctness: measure the released
    share that is wrong on your own documents before relying on the 50 midpoint."""
    if pipe is None:
        import torch
        from transformers import AutoModel
        # AutoModel loads the checkpoint's own NemotronForDecision class. Check the class: with a code cache that is not
        # writable (set HF_MODULES_CACHE), a generic class can load instead and score every input the same.
        m = AutoModel.from_pretrained(model, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
        if type(m).__name__ != "NemotronForDecision":
            raise RuntimeError(f"loaded {type(m).__name__} instead of the checkpoint's decision class")

        def pipe(request):
            return m.system_one(**request)["answers"]

    def p_yes(state, instructions):
        return float(pipe({"state": state, "questions": {"x": {"type": "noul", "instructions": instructions}}})["x"]["noul"])

    def answer(context: str, question: str, ans: str) -> float:
        return 1.0 - p_yes({"context": context, "question": question, "proposed_answer": ans}, ANSWER_INSTRUCTIONS)

    def request(context: str, question: str, ans: str) -> float:
        return 1.0 - p_yes({"context": context, "question": question}, QUESTION_INSTRUCTIONS)
    return {ANSWER: answer, QUESTION: request}


def combined_scorer(scorers: dict, combine: str = "max") -> Callable:
    """One scorer(context, question, answer) -> risk from the two decision scorers. Use it as the checker of a stage 7
    verifier, `Verifier(identity, checker=QuestionEvaluator(identity, family="decision", scorer=..., threshold=limit))`,
    so that a release from any stage 5 is revoked when the decision model's risk for the answer or for the request
    reaches the limit. In the tests on the DGX Spark this was the configuration with the fewest hallucinated answers."""
    if combine not in ("mean", "max"):
        raise ValueError(f"unknown way to combine risks: {combine!r}")
    missing = {ANSWER, QUESTION} - set(scorers)
    if missing:
        raise ValueError(f"missing decision scorers {sorted(missing)}")

    def score(context: str, question: str, answer: str) -> float:
        a, q = scorers[ANSWER](context, question, answer), scorers[QUESTION](context, question, answer)
        return max(a, q) if combine == "max" else (a + q) / 2
    return score

