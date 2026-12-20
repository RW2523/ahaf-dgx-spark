"""Plug validated response-level detectors (MiniCheck, SummaC, an LLM judge, ...) into AHAF as evaluator families.

A response-level detector returns one risk in [0, 1] for (context, answer). Following Section V-E-1, that risk
feeds the factual-error component as F = 100 x risk, and every claim of the answer receives the same verdict
(CONTRADICT if risk >= threshold, else SUPPORT). With only F available the default HRS is at most 30, so use
calibrated bands (ahaf.calibration) with these evaluators.

The scorer factories below import their packages lazily, so the core package needs neither.
They have been written against the packages' public interfaces but were not run in this environment (no model
downloads); run tests/test_detectors.py and experiments/ragtruth/run_ragtruth.py locally to confirm.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from .agents import Evaluator
from .hrs import hrs
from .records import Evaluation, GroundedContext, HRSComponents, Response, Verdict
from .text_eval import claims_from_text, context_text

Scorer = Callable[[str, str], float]


@dataclass
class ResponseLevelEvaluator(Evaluator):
    scorer: Scorer = None
    threshold: float = 0.5

    def evaluate(self, resp: Response, ctx: GroundedContext) -> Evaluation:
        if self.scorer is None:
            raise ValueError("ResponseLevelEvaluator needs a scorer(context, answer) -> risk")
        risk = float(self.scorer(context_text(ctx), resp.text))
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"scorer returned risk {risk} outside [0, 1]")
        claims = resp.claims or claims_from_text(resp.text)
        v = Verdict.CONTRADICT if risk >= self.threshold else Verdict.SUPPORT
        comps = HRSComponents(G=0.0, F=100.0 * risk, Q=0.0, C=0.0)
        return Evaluation(self.agent_id, self.family, resp.model_id, [v] * len(claims), comps,
                          hrs(comps, self.weights))


def minicheck_scorer(model_name: str = "flan-t5-large", cache_dir: str | None = None) -> Scorer:
    """MiniCheck (Tang et al., EMNLP 2024): risk = 1 - P(supported). pip install minicheck (see its README)."""
    from minicheck.minicheck import MiniCheck  # lazy import
    mc = MiniCheck(model_name=model_name, cache_dir=cache_dir)

    def score(context: str, answer: str) -> float:
        _, prob, _, _ = mc.score(docs=[context], claims=[answer])
        return 1.0 - float(prob[0])
    return score


def summac_scorer(model_name: str = "vitc", device: str = "cpu") -> Scorer:
    """SummaC-ZS (Laban et al., TACL 2022): risk = 1 - (score + 1) / 2. pip install summac."""
    from summac.model_summac import SummaCZS  # lazy import
    m = SummaCZS(granularity="sentence", model_name=model_name, device=device)

    def score(context: str, answer: str) -> float:
        s = float(m.score([context], [answer])["scores"][0])
        return min(1.0, max(0.0, 1.0 - (s + 1.0) / 2.0))
    return score


def ollama_judge_scorer(model: str = "mistral:7b", url: str = "http://localhost:11434/api/generate",
                        timeout: float = 120.0) -> Scorer:
    """LLM judge served by Ollama. Returns 1.0 if the judge answers UNSUPPORTED, else 0.0.
    The paper found a 7B judge close to chance (Stage A); validate before use."""
    prompt = ("You check answers against a source.\nSOURCE:\n{c}\n\nANSWER:\n{a}\n\n"
              "Is every statement in the ANSWER supported by the SOURCE? Reply with exactly one word: "
              "SUPPORTED or UNSUPPORTED.")

    def score(context: str, answer: str) -> float:
        body = json.dumps({"model": model, "prompt": prompt.format(c=context, a=answer), "stream": False,
                           "options": {"temperature": 0}}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())["response"].strip().upper()
        return 1.0 if "UNSUPPORTED" in out else 0.0
    return score
