"""Stages 4-7 agents: generators, evaluators, approvers, verifiers."""
from __future__ import annotations

import functools
import inspect
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from .crypto import Identity
from .hrs import DEFAULT_WEIGHTS, hrs
from .records import (Attestation, Claim, Evaluation, GroundedContext, HRSComponents, Request, Response,
                      Verdict, Vote)


# --------------------------------------------------------------------------- Stage 4: generators
class Generator(Protocol):
    model_id: str
    family: str

    def generate(self, req: Request, ctx: GroundedContext) -> Response: ...


@dataclass
class CallableGenerator:
    """Wraps any model call. `fn(request, context) -> Response`; for a real LLM, fn must also extract atomic claims."""
    model_id: str
    fn: Callable[[Request, GroundedContext], Response]
    family: str = "custom"

    def generate(self, req: Request, ctx: GroundedContext) -> Response:
        r = self.fn(req, ctx)
        r.model_id = self.model_id
        return r


@dataclass
class ScriptedGenerator:
    """Deterministic generator returning a fixed set of claims (for tests and demonstrations)."""
    model_id: str
    claims: list[Claim]
    family: str = "scripted"
    reasoning: list = field(default_factory=list)

    def generate(self, req: Request, ctx: GroundedContext) -> Response:
        text = "; ".join(f"{c.subject} {c.attribute} is {c.value}" for c in self.claims)
        return Response(self.model_id, text, list(self.claims), list(self.reasoning))


@dataclass
class NoisyGenerator:
    """Simulated generator: restates facts from the grounded context, but with probability p_contradict
    changes a value and with probability p_invent adds an unsupported claim. Seeded for repeatability."""
    model_id: str
    p_contradict: float
    p_invent: float
    seed: int
    family: str = "simulated"
    cite: bool = True

    def generate(self, req: Request, ctx: GroundedContext) -> Response:
        rng = random.Random(f"{self.seed}|{self.model_id}|{req.request_id}")
        claims = []
        for d in ctx.documents:
            for f in d.facts:
                value = f.value
                if rng.random() < self.p_contradict:
                    value = f"{f.value}-wrong{rng.randint(1, 3)}"
                claims.append(Claim(f.subject, f.attribute, value, d.doc_id if self.cite else None))
        if rng.random() < self.p_invent:
            claims.append(Claim("unknown-entity", "property", f"invented-{rng.randint(1, 3)}", None))
        return Response(self.model_id, "; ".join(f"{c.subject} {c.attribute} {c.value}" for c in claims), claims)


# --------------------------------------------------------------------------- Stage 5: evaluators
@functools.lru_cache(maxsize=None)
def _takes_request(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "req" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _with_request(method, req, *args):
    """Call an evaluate/attest method, passing the stage-1 request as `req=` when the method declares it.
    Agents written against the original interface (no `req` parameter) are called as before."""
    if req is not None and _takes_request(getattr(method, "__func__", method)):
        return method(*args, req=req)
    return method(*args)


def evaluate_with_request(evaluator, resp: Response, ctx: GroundedContext, req: Optional[Request] = None):
    return _with_request(evaluator.evaluate, req, resp, ctx)


def attest_with_request(verifier, resp: Response, ctx: GroundedContext, audit_findings: list[str],
                        req: Optional[Request] = None):
    return _with_request(verifier.attest, req, resp, ctx, audit_findings)


@functools.lru_cache(maxsize=None)
def _takes_evidence(fn) -> bool:
    try:
        return "evidence" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def vote_with_evidence(approver, agg: float, claim_status: dict, flagged: list, evidence: dict):
    """Call vote, passing the stage 2-5 evidence when the method declares an `evidence` parameter."""
    if _takes_evidence(getattr(approver.vote, "__func__", approver.vote)):
        return approver.vote(agg, claim_status, flagged, evidence=evidence)
    return approver.vote(agg, claim_status, flagged)


def _norm(v: str) -> str:
    v = v.lower().strip()
    v = re.sub(r"(?<=\d),(?=\d{3}\b)", "", v)        # 1,000 -> 1000
    v = re.sub(r"[^a-z0-9.%-]+", " ", v)          # keep minus signs: "-7.8" must not match "7.8"
    v = re.sub(r"(?<![0-9])-(?![0-9])", " ", v)     # but drop hyphens that are not number signs
    return re.sub(r"\s+", " ", v).strip()


@dataclass
class Evaluator:
    """Claim-level evaluator. Each instance belongs to a detector `family` (exact, normalized, token)."""
    identity: Identity
    family: str = "exact"
    token_threshold: float = 0.6
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))   # Eq. (8) weights, calibratable

    @property
    def agent_id(self) -> str:
        return self.identity.agent_id

    def _match(self, a: str, b: str) -> bool:
        if self.family == "exact":
            return a.strip().lower() == b.strip().lower()
        if self.family == "normalized":
            return _norm(a) == _norm(b)
        if self.family == "token":
            ta, tb = set(_norm(a).split()), set(_norm(b).split())
            return bool(ta | tb) and len(ta & tb) / len(ta | tb) >= self.token_threshold
        raise ValueError(f"unknown evaluator family {self.family}")

    def check_claim(self, claim: Claim, ctx: GroundedContext) -> Verdict:
        """SUPPORT / CONTRADICT / NO COVERAGE against the grounded context (Section IV-C)."""
        found = False
        for d in ctx.documents:
            for f in d.facts:
                if f.key == claim.key:
                    found = True
                    if self._match(f.value, claim.value):
                        return Verdict.SUPPORT
        return Verdict.CONTRADICT if found else Verdict.NO_COVERAGE

    def _citation_ok(self, claim: Claim, ctx: GroundedContext) -> bool:
        if not claim.citation:
            return False
        for d in ctx.documents:
            if d.doc_id == claim.citation:
                return any(f.key == claim.key and self._match(f.value, claim.value) for f in d.facts)
        return False

    def evaluate(self, resp: Response, ctx: GroundedContext, req: Optional[Request] = None) -> Evaluation:
        """`req` is the stage-1 request. Claim-level evaluators do not use it; question-aware detectors do
        (see ahaf.detectors.ResponseLevelEvaluator)."""
        verdicts = [self.check_claim(c, ctx) for c in resp.claims]
        n = len(verdicts)
        if n == 0:   # an answer with no checkable claims carries no grounded content
            comps = HRSComponents(G=100.0, F=0.0, Q=0.0, C=100.0)
        else:
            G = 100.0 * sum(v is Verdict.NO_COVERAGE for v in verdicts) / n
            F = 100.0 * sum(v is Verdict.CONTRADICT for v in verdicts) / n
            C = 100.0 * sum(not self._citation_ok(c, ctx) for c in resp.claims) / n
            steps = resp.reasoning
            bad = sum(1 for s in steps
                      if verdicts[s.conclusion] is not Verdict.SUPPORT
                      or any(verdicts[p] is not Verdict.SUPPORT for p in s.premises))
            Q = 100.0 * bad / len(steps) if steps else 0.0
            comps = HRSComponents(G=G, F=F, Q=Q, C=C)
        return Evaluation(self.agent_id, self.family, resp.model_id, verdicts, comps, hrs(comps, self.weights))


# --------------------------------------------------------------------------- Stage 6: approvers
@dataclass
class PolicyApprover:
    """Automated stand-in for a human approver: approves when the aggregated HRS is within its limit and
    no consensus CONTRADICT claim remains. In deployment each approver is an accountable person (Table V)."""
    identity: Identity
    max_hrs: float = 40.0
    reject_on_flags: bool = False
    # Unsupported claims are a share of the score, so supported ones dilute them: with Eq. (8) and the limit of 40, an
    # answer is released with up to 80% uncited, unsupported claims. "high_risk" rejects any unsupported claim on a
    # request classed high risk, "always" on every request, "never" keeps the original rule.
    block_unsupported: str = "never"

    def __post_init__(self):
        if self.block_unsupported not in ("never", "high_risk", "always"):
            raise ValueError(f"unknown block_unsupported {self.block_unsupported!r}")

    @property
    def agent_id(self) -> str:
        return self.identity.agent_id

    def vote(self, aggregated_hrs: float, claim_status: dict[str, str], flagged: list[str],
             evidence: Optional[dict] = None) -> Vote:
        evidence = evidence or {}
        contradicted = [k for k, v in claim_status.items() if v == Verdict.CONTRADICT.value]
        if contradicted:
            return Vote(self.agent_id, False, f"contradicted claims: {', '.join(sorted(contradicted))}")
        if self.block_unsupported == "always" or (self.block_unsupported == "high_risk"
                                                  and evidence.get("risk_class") == "high"):
            unsupported = [k for k, v in claim_status.items() if v != Verdict.SUPPORT.value]
            if unsupported:
                return Vote(self.agent_id, False, f"unsupported claims: {', '.join(sorted(unsupported))}")
        # a fitted release limit for this risk class applies beside the approver's own limit; the stricter one binds
        own = self.max_hrs
        limit = own if evidence.get("limit") is None else min(own, evidence["limit"])
        if aggregated_hrs > limit:
            return Vote(self.agent_id, False, f"HRS {aggregated_hrs:.1f} exceeds limit {limit:.1f}")
        if self.reject_on_flags and flagged:
            return Vote(self.agent_id, False, f"unresolved cross-model disagreement on {len(flagged)} claim(s)")
        return Vote(self.agent_id, True, f"HRS {aggregated_hrs:.1f} within limit {limit:.1f}")


@dataclass
class EvidenceApprover:
    """Approver that judges one kind of evidence, so that approvers can disagree and a quorum can bind. n copies of
    `PolicyApprover` apply one rule to one number and always vote alike.

      score      the aggregated score is within the limit (and no claim is contradicted)
      refusals   at most `max_refused` of the generators refused to answer
      agreement  at least `min_same` generators, or all that answered, give the same answer in meaning"""
    identity: Identity
    view: str = "score"
    max_hrs: float = 100.0
    max_refused: float = 0.0
    min_same: int = 2

    def __post_init__(self):
        if self.view not in ("score", "refusals", "agreement"):
            raise ValueError(f"unknown approver view {self.view!r}")

    @property
    def agent_id(self) -> str:
        return self.identity.agent_id

    def vote(self, aggregated_hrs, claim_status, flagged, evidence: Optional[dict] = None) -> Vote:
        e = evidence or {}
        if self.view == "score":
            return PolicyApprover(self.identity, max_hrs=self.max_hrs).vote(aggregated_hrs, claim_status, flagged, e)
        if self.view == "refusals":
            x = e.get("refused_share", 0.0)
            return Vote(self.agent_id, x <= self.max_refused, f"{x:.0%} of generators refused, limit {self.max_refused:.0%}")
        need = min(self.min_same, e.get("answers", 1))
        k = e.get("same_answer_count", 1)
        return Vote(self.agent_id, k >= need, f"{k} generators give this answer, {need} needed")


# --------------------------------------------------------------------------- Stage 7: verifiers
@dataclass
class Verifier:
    """Independently re-checks the released response against the evidence and audits prior records."""
    identity: Identity
    family: str = "normalized"
    max_hrs: float = 40.0
    # optional custom claim checker. Default: Evaluator of `family`, or a word-overlap check when the context has only
    # passage text (a structured check finds no facts there and would revoke every release)
    checker: Optional[Evaluator] = None

    @property
    def agent_id(self) -> str:
        return self.identity.agent_id

    @property
    def checker_family(self) -> str:
        return self.checker.family if self.checker is not None else self.family

    def _default_checker(self, ctx: GroundedContext) -> Evaluator:
        if ctx.documents and not any(d.facts for d in ctx.documents) and any(d.text for d in ctx.documents):
            from .text_eval import TextEvaluator     # text_eval imports this module
            return TextEvaluator(self.identity, family="overlap")
        return Evaluator(self.identity, family=self.family)

    def attest(self, resp: Response, ctx: GroundedContext, audit_findings: list[str],
               req: Optional[Request] = None) -> Attestation:
        checker = self.checker or self._default_checker(ctx)
        ev = evaluate_with_request(checker, resp, ctx, req)
        findings = list(audit_findings)
        # A contradiction is a CONTRADICT verdict. For claim-level checkers this equals F > 0; for a
        # response-level detector F is a continuous risk, which is above zero for every answer.
        if any(v is Verdict.CONTRADICT for v in ev.verdicts):
            findings.append(f"independent check found contradicted claims (F={ev.components.F:.1f})")
        if ev.hrs > self.max_hrs:
            findings.append(f"independent HRS {ev.hrs:.1f} exceeds {self.max_hrs:.1f}")
        return Attestation(self.agent_id, confirmed=not findings, findings=findings)
