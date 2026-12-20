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
from typing import Callable, Optional

from .agents import Evaluator
from .hrs import hrs
from .records import Evaluation, GroundedContext, HRSComponents, Request, Response, Verdict
from .text_eval import claims_from_text, context_text

Scorer = Callable[[str, str], float]


@dataclass
class ResponseLevelEvaluator(Evaluator):
    """`question_aware=True` checks the question and the answer together instead of the answer alone.

    An answer to a question the sources cannot answer is usually built from the sources' own words, so the
    answer alone looks supported. Stated together with its question ("Who founded X? Jane Doe.") it is a
    claim the sources do not entail. The request reaches the evaluator through evaluate(..., req=request);
    without a request the answer is checked alone, as before."""
    scorer: Scorer = None
    threshold: float = 0.5
    question_aware: bool = False
    qa_template: str = "{question} {answer}"

    def statement(self, resp: Response, req: Optional[Request] = None) -> str:
        """The text handed to the scorer as the claim."""
        if self.question_aware and req is not None and req.query.strip():
            return self.qa_template.format(question=req.query.strip(), answer=resp.text)
        return resp.text

    def evaluate(self, resp: Response, ctx: GroundedContext, req: Optional[Request] = None) -> Evaluation:
        if self.scorer is None:
            raise ValueError("ResponseLevelEvaluator needs a scorer(context, answer) -> risk")
        risk = float(self.scorer(context_text(ctx), self.statement(resp, req)))
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"scorer returned risk {risk} outside [0, 1]")
        claims = resp.claims or claims_from_text(resp.text, keep_short=True)
        v = Verdict.CONTRADICT if risk >= self.threshold else Verdict.SUPPORT
        comps = HRSComponents(G=0.0, F=100.0 * risk, Q=0.0, C=0.0)
        return Evaluation(self.agent_id, self.family, resp.model_id, [v] * len(claims), comps,
                          hrs(comps, self.weights))


@dataclass
class QuestionEvaluator(Evaluator):
    """One detector family that sees context, question and answer: `scorer(context, question, answer) -> risk`.
    Use it for detectors that do not take one statement, such as an extractive reader that scores whether the context
    holds an answer to the question at all, or a model asked a yes/no question about the answer."""
    scorer: Callable[[str, str, str], float] = None
    threshold: float = 0.5

    def evaluate(self, resp: Response, ctx: GroundedContext, req: Optional[Request] = None) -> Evaluation:
        if self.scorer is None or req is None:
            raise ValueError("QuestionEvaluator needs a scorer and the request")
        risk = float(self.scorer(context_text(ctx), req.query.strip(), resp.text))
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"scorer returned risk {risk} outside [0, 1]")
        claims = resp.claims or claims_from_text(resp.text, keep_short=True)
        v = Verdict.CONTRADICT if risk >= self.threshold else Verdict.SUPPORT
        comps = HRSComponents(G=0.0, F=100.0 * risk, Q=0.0, C=0.0)
        return Evaluation(self.agent_id, self.family, resp.model_id, [v] * len(claims), comps,
                          hrs(comps, self.weights))


ANSWER_PROMPT = (
    "Context:\n{c}\n\nQuestion: {q}\nProposed answer: {a}\n\nDoes the context state that the proposed answer is the "
    "answer to exactly this question? Every name, date, place and condition in the question must match the context. "
    "Reply Yes or No.")


def ollama_yes_no_scorer(model: str, url: str = "http://localhost:11434/api/chat", prompt: str = ANSWER_PROMPT,
                         num_ctx: int = 4096, timeout: float = 300.0) -> Callable[[str, str, str], float]:
    """A local LLM as a graded detector: risk = 1 - P(Yes), read from the token probabilities. The word a small judge
    prints is close to useless (Stage A); the probability behind it ranks answers."""
    import math

    def score(context: str, question: str, answer: str) -> float:
        body = {"model": model, "stream": False, "logprobs": True, "top_logprobs": 20,
                "options": {"temperature": 0, "seed": 0, "num_predict": 4 if model.startswith("qwen3") else 1,
                            "num_ctx": num_ctx},
                "messages": [{"role": "system", "content": "You check whether a context answers a question. You reply "
                                                           "with one word, Yes or No."},
                             {"role": "user", "content": prompt.format(c=context, q=question, a=answer)}]}
        if model.startswith("qwen3"):
            body["think"] = False
        r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=timeout) as f:
            lp = json.loads(f.read())["logprobs"]
        # a model can emit an empty thinking block first: read the first position that holds a yes or a no
        top = next((p for p in lp if p["token"].strip().lower() in ("yes", "no")), lp[0])["top_logprobs"]
        y = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "yes")
        n = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "no")
        return 1.0 - y / (y + n) if y + n > 0 else 0.5
    return score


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
