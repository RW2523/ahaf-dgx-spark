"""The multi-agent AHAF logical flow of Fig. 6.

Stages 1-3 run once and produce a single grounded context. Stages 4-7 are each carried out by n agents:
n generators, n evaluators (each assessing every response), n approvers (k-of-n quorum) and n verifiers.
Every record is written to one hash-chained ledger (stage 8). n = 1 gives the single-agent flow of Fig. 5.
"""
from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Optional

from .agents import Evaluator, Generator, PolicyApprover, Verifier
from .grounding import GroundingLayer
from .hrs import risk_level
from .ledger import Ledger
from .records import (Decision, Evaluation, GroundedContext, Request, Response, RiskLevel, Status, Verdict)


# ------------------------------------------------------------------ quorum policy (Section V-C, Table VI)
@dataclass
class QuorumPolicy:
    """Per-band rule: 'one', 'majority', 'all', 'block' (regenerate) or 'escalate' (block + exception).

    Default follows Table VI default actions and the Section V-C example: one approval in the Low band,
    a majority in Moderate/High, Critical blocked for regeneration, Unacceptable blocked and escalated.
    Set CRITICAL to 'all' to require unanimity instead of blocking."""
    rules: dict = field(default_factory=lambda: {
        RiskLevel.LOW: "one",
        RiskLevel.MODERATE: "majority",
        RiskLevel.HIGH: "majority",
        RiskLevel.CRITICAL: "block",
        RiskLevel.UNACCEPTABLE: "escalate",
    })

    def required(self, level: RiskLevel, n: int) -> Optional[int]:
        rule = self.rules[level]
        if rule == "one":
            return 1
        if rule == "majority":
            return n // 2 + 1
        if rule == "all":
            return n
        if rule in ("block", "escalate"):
            return None
        raise ValueError(f"unknown quorum rule {rule!r}")


@dataclass
class AHAFConfig:
    require_distinct_evaluator_families: bool = True
    verifier_rule: str = "majority"        # how many verifier confirmations keep a release in force
    high_risk_min_band_rule: Optional[str] = "majority"   # minimum quorum for requests classed high risk
    bands: Optional[list] = None   # calibrated Table VI band limits (see ahaf.calibration); None = design values


class AHAFPipeline:
    def __init__(self, grounding: GroundingLayer, generators: list[Generator], evaluators: list[Evaluator],
                 approvers: list[PolicyApprover], verifiers: list[Verifier], ledger: Ledger,
                 policy: Optional[QuorumPolicy] = None, config: Optional[AHAFConfig] = None) -> None:
        self.grounding, self.generators, self.evaluators = grounding, generators, evaluators
        self.approvers, self.verifiers, self.ledger = approvers, verifiers, ledger
        self.policy = policy or QuorumPolicy()
        self.config = config or AHAFConfig()
        self._validate()

    # -------------------------------------------------------------- configuration checks
    def _validate(self) -> None:
        sizes = {len(self.generators), len(self.evaluators), len(self.approvers), len(self.verifiers)}
        if len(sizes) != 1 or 0 in sizes:
            raise ValueError("stages 4-7 must each have the same number n >= 1 of agents (Fig. 6)")
        ids = [g.model_id for g in self.generators]
        if len(ids) != len(set(ids)):
            raise ValueError("generator model ids must be unique")
        fams = [e.family for e in self.evaluators]
        if self.config.require_distinct_evaluator_families and len(fams) != len(set(fams)):
            raise ValueError("each evaluator should use a different detector family (Section V-C)")
        for a in [*self.evaluators, *self.approvers, *self.verifiers]:
            if not self.ledger.registry.known(a.agent_id):
                raise ValueError(f"agent {a.agent_id} is not registered with the permissioned ledger")

    @property
    def n(self) -> int:
        return len(self.generators)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _flag_disagreements(responses: list[Response]) -> list[str]:
        """Claim keys on which the candidate responses give different values (cross-model disagreement)."""
        values: dict[str, set[str]] = {}
        for r in responses:
            for c in r.claims:
                values.setdefault(c.key, set()).add(c.value.strip().lower())
        return sorted(k for k, v in values.items() if len(v) > 1)

    @staticmethod
    def _claim_status(resp: Response, evals: list[Evaluation]) -> tuple[dict[str, str], list[str]]:
        """Consensus verdict per claim of the selected response (majority over evaluators);
        claims where evaluators disagree are also returned for flagging."""
        status, split = {}, []
        for i, c in enumerate(resp.claims):
            votes = Counter(e.verdicts[i].value for e in evals if i < len(e.verdicts))
            if not votes:
                status[c.key] = Verdict.UNVERIFIED.value
                continue
            top, cnt = votes.most_common(1)[0]
            tied = [v for v, k in votes.items() if k == cnt]
            # ties resolve to the most conservative verdict
            order = [Verdict.CONTRADICT.value, Verdict.NO_COVERAGE.value, Verdict.SUPPORT.value]
            status[c.key] = min(tied, key=order.index)
            if len(votes) > 1:
                split.append(c.key)
        return status, split

    def _audit(self, request_id: str, approvals: int, required: int) -> list[str]:
        findings = []
        ok, problems = self.ledger.verify_new()
        if not ok:
            findings += problems
        counts = self.ledger.count_by_type(request_id)
        if counts.get("RESPONSE", 0) != self.n:
            findings.append(f"expected {self.n} RESPONSE records, found {counts.get('RESPONSE', 0)}")
        if counts.get("EVALUATION", 0) != self.n * self.n:
            findings.append(f"expected {self.n * self.n} EVALUATION records, found {counts.get('EVALUATION', 0)}")
        if counts.get("VOTE", 0) != self.n:
            findings.append(f"expected {self.n} VOTE records, found {counts.get('VOTE', 0)}")
        if approvals < required:
            findings.append(f"release recorded with {approvals} approvals, {required} required")
        return findings

    # -------------------------------------------------------------- main flow
    def run(self, req: Request) -> Decision:
        L, rid = self.ledger, req.request_id
        # Stages 1-3: run once, one grounded context
        L.append("REQUEST", rid, "requester", {"query": req.query, "use_case": req.use_case,
                                                "business_purpose": req.business_purpose,
                                                "declared_risk": req.declared_risk})
        ctx: GroundedContext = self.grounding.ground(req)
        L.append("CONTEXT", rid, self.grounding.agent_id, {
            "risk_class": ctx.risk_class,
            "documents": [{"doc_id": d.doc_id, "source": d.source} for d in ctx.documents]})

        # Stage 4: n generators, same context
        responses = [g.generate(req, ctx) for g in self.generators]
        for r in responses:
            L.append("RESPONSE", rid, r.model_id, {"model_id": r.model_id, "text": r.text,
                                                   "claims": [asdict(c) for c in r.claims]})

        # Stage 5: every evaluator assesses every response (n x n), each evaluation signed
        by_model: dict[str, list[Evaluation]] = {r.model_id: [] for r in responses}
        for ev_agent in self.evaluators:
            for r in responses:
                ev = ev_agent.evaluate(r, ctx)
                payload = {"evaluator": ev.evaluator_id, "family": ev.family, "model_id": ev.model_id,
                           "verdicts": [v.value for v in ev.verdicts], "components": asdict(ev.components),
                           "hrs": ev.hrs}
                L.append("EVALUATION", rid, ev_agent.agent_id, payload, ev_agent.identity.sign(payload))
                by_model[r.model_id].append(ev)
        median_hrs = {m: statistics.median(e.hrs for e in evs) for m, evs in by_model.items()}
        order = [r.model_id for r in responses]
        selected_id = min(order, key=lambda m: (median_hrs[m], order.index(m)))
        selected = next(r for r in responses if r.model_id == selected_id)
        claim_status, evaluator_split = self._claim_status(selected, by_model[selected_id])
        flagged = sorted(set(self._flag_disagreements(responses)) | set(evaluator_split))
        agg = median_hrs[selected_id]
        level = risk_level(agg, self.config.bands) if self.config.bands else risk_level(agg)
        L.append("AGGREGATE", rid, "aggregator", {
            "median_hrs": median_hrs, "selected_model": selected_id, "aggregated_hrs": agg,
            "risk_level": level.value, "claim_status": claim_status, "flagged_claims": flagged})

        counts = {"generator_calls": self.n, "evaluations": self.n * self.n}
        rule = self.policy.rules[level]
        required = self.policy.required(level, self.n)
        if required is not None and ctx.risk_class == "high" and self.config.high_risk_min_band_rule:
            floor = QuorumPolicy(rules={level: self.config.high_risk_min_band_rule}).required(level, self.n)
            required = max(required, floor)

        # Table VI: Critical -> block and regenerate; Unacceptable -> block, escalate, record exception
        if required is None:
            status = Status.BLOCKED_ESCALATED if rule == "escalate" else Status.BLOCKED_REGENERATE
            L.append("DECISION", rid, "aggregator", {"status": status.value, "risk_level": level.value,
                                                     "selected_model": selected_id})
            L.append("EXCEPTION", rid, "aggregator", {
                "reason": f"HRS {agg:.1f} in {level.value} band", "action": rule,
                "escalated_to": "verifiers" if rule == "escalate" else None})
            return self._decision(rid, status, selected_id, agg, level, None, 0, flagged, claim_status,
                                  {**counts, "votes": 0, "attestations": 0})

        # Stage 6: collective approval, k-of-n signed votes, dissent recorded
        votes = [a.vote(agg, claim_status, flagged) for a in self.approvers]
        for a, v in zip(self.approvers, votes):
            payload = asdict(v)
            L.append("VOTE", rid, a.agent_id, payload, a.identity.sign(payload))
        approvals = sum(v.approve for v in votes)
        released = approvals >= required
        status = Status.RELEASED if released else Status.REJECTED
        L.append("DECISION", rid, "aggregator", {
            "status": status.value, "approvals": approvals, "required": required, "n": self.n,
            "dissent": [asdict(v) for v in votes if not v.approve]})
        counts["votes"] = self.n
        if not released:
            return self._decision(rid, status, selected_id, agg, level, required, approvals, flagged,
                                  claim_status, {**counts, "attestations": 0})

        # Stage 7: independent verification of the released response, signed attestations
        audit = self._audit(rid, approvals, required)
        atts = [v.attest(selected, ctx, audit) for v in self.verifiers]
        for vf, at in zip(self.verifiers, atts):
            payload = asdict(at)
            L.append("ATTESTATION", rid, vf.agent_id, payload, vf.identity.sign(payload))
        confirmed = sum(a.confirmed for a in atts)
        need = {"one": 1, "majority": self.n // 2 + 1, "all": self.n}[self.config.verifier_rule]
        if confirmed < need:
            status = Status.RELEASE_REVOKED
        if confirmed < self.n:
            L.append("EXCEPTION", rid, "aggregator", {
                "reason": "verifier findings", "confirmed": confirmed, "n": self.n,
                "findings": sorted({f for a in atts for f in a.findings})})
        L.append("FINAL", rid, "aggregator", {"status": status.value, "verifier_confirmations": confirmed})
        counts["attestations"] = self.n
        return self._decision(rid, status, selected_id, agg, level, required, approvals, flagged,
                              claim_status, counts)

    def _decision(self, rid, status, selected, agg, level, required, approvals, flagged, claim_status, counts):
        return Decision(rid, status, selected, agg, level, required, approvals, flagged, claim_status, counts,
                        self.ledger.head)


def claim_status_from_ledger(ledger: Ledger, request_id: str, claim_keys: list[str]) -> dict[str, str]:
    """Read claim-level status back from the ledger. Any claim whose status is missing is UNVERIFIED (Section V-B)."""
    aggs = ledger.records(request_id, "AGGREGATE")
    stored = aggs[-1].payload["claim_status"] if aggs else {}
    return {k: stored.get(k, Verdict.UNVERIFIED.value) for k in claim_keys}
