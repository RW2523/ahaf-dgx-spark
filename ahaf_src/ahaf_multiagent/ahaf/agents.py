"""Stages 4-7 agents: generators, evaluators, approvers, verifiers."""
from __future__ import annotations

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

    def evaluate(self, resp: Response, ctx: GroundedContext) -> Evaluation:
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

    @property
    def agent_id(self) -> str:
        return self.identity.agent_id

    def vote(self, aggregated_hrs: float, claim_status: dict[str, str], flagged: list[str]) -> Vote:
        contradicted = [k for k, v in claim_status.items() if v == Verdict.CONTRADICT.value]
        if contradicted:
            return Vote(self.agent_id, False, f"contradicted claims: {', '.join(sorted(contradicted))}")
        if aggregated_hrs > self.max_hrs:
            return Vote(self.agent_id, False, f"HRS {aggregated_hrs:.1f} exceeds limit {self.max_hrs:.1f}")
        if self.reject_on_flags and flagged:
            return Vote(self.agent_id, False, f"unresolved cross-model disagreement on {len(flagged)} claim(s)")
        return Vote(self.agent_id, True, f"HRS {aggregated_hrs:.1f} within limit {self.max_hrs:.1f}")


# --------------------------------------------------------------------------- Stage 7: verifiers
@dataclass
class Verifier:
    """Independently re-checks the released response against the evidence and audits prior records."""
    identity: Identity
    family: str = "normalized"
    max_hrs: float = 40.0
    checker: Optional[Evaluator] = None     # optional custom claim checker (default: Evaluator of `family`)

    @property
    def agent_id(self) -> str:
        return self.identity.agent_id

    def attest(self, resp: Response, ctx: GroundedContext, audit_findings: list[str]) -> Attestation:
        checker = self.checker or Evaluator(self.identity, family=self.family)
        ev = checker.evaluate(resp, ctx)
        findings = list(audit_findings)
        if ev.components.F > 0:
            findings.append(f"independent check found contradicted claims (F={ev.components.F:.1f})")
        if ev.hrs > self.max_hrs:
            findings.append(f"independent HRS {ev.hrs:.1f} exceeds {self.max_hrs:.1f}")
        return Attestation(self.agent_id, confirmed=not findings, findings=findings)
