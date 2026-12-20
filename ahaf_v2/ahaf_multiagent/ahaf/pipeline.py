"""The multi-agent AHAF logical flow of Fig. 6.

Stages 1-3 run once and produce a single grounded context. Stages 4-7 are each carried out by n agents:
n generators, n evaluators (each assessing every response), n approvers (k-of-n quorum) and n verifiers.
Every record is written to one hash-chained ledger (stage 8). n = 1 gives the single-agent flow of Fig. 5.
"""
from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Optional

from .abstention import required_abstentions, rule_for_risk, validate_rule
from .agents import (Evaluator, Generator, PolicyApprover, Verifier, attest_with_request, evaluate_with_request,
                     vote_with_evidence)
from .agreement import disagree_shares
from .fusion import DISAGREE, REFUSED
from .grounding import GroundingLayer
from .hrs import rescaled, risk_level, with_floors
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
    # Refusal handling (see ahaf.abstention). None keeps the original flow, in which a refusal is scored as an
    # unsupported answer. With a detector, refusals are never scored, and the refusal itself is released when
    # at least `abstention_rule` generators refuse: 'one', 'majority', 'all' or an integer. A mapping from the
    # stage 2 risk class to one of those, with a "default" entry, sets the rule by risk: for example
    # ahaf.abstention.RISK_BASED_RULE, {"high": "one", "default": 2}.
    abstention_detector: Optional[object] = None
    abstention_rule: object = "one"
    # What is released as the refusal. A fixed sentence, not a generator's own wording, so that nothing a
    # model added after "I cannot answer" leaves the system unchecked.
    abstention_message: str = "The sources provided do not contain the answer to this question."
    # ---- version 3 options. Each default keeps the earlier behaviour.
    # Stage 5 aggregation. A fitted FusionModel replaces the median of the evaluators' HRS values; the aggregated
    # score is then 100 x the estimated probability that the answer is unacceptable, and the model's limit for the
    # request's risk class is the release limit. See ahaf.fusion.
    fusion: Optional[object] = None
    # "median", or "median_high": with an even number of evaluators the mean of the two middle scores lets n/2
    # faulty evaluators halve the score; the higher of the two does not.
    score_aggregate: str = "median"
    # Components measured in this deployment, e.g. "GFC". Set to put HRS on the scale the bands assume (100 = the
    # worst answer these components can describe). None keeps Eq. (8) as written, which cannot exceed 70.
    rescale_components: Optional[str] = None
    # Band by rule: a contradicted claim puts an answer in the Critical band at least, an unsupported one in High.
    verdict_floors: bool = False
    # Which answer is forwarded (ahaf.selection.SelectionPolicy). None forwards the lowest score.
    selection: Optional[object] = None
    # Compares answers by meaning (ahaf.agreement.SameMeaning) for the cross-model flag, the selection policy and
    # the fusion model. None compares claim strings.
    same_meaning: Optional[object] = None
    # Refuse a configuration in which a verifier uses a detector family that stage 5 already used.
    require_independent_verifiers: bool = False
    # What the requester is told when an answer is withheld. None returns no text, as before.
    withheld_message: Optional[str] = None


class AHAFPipeline:
    def __init__(self, grounding: GroundingLayer, generators: list[Generator], evaluators: list[Evaluator],
                 approvers: list[PolicyApprover], verifiers: list[Verifier], ledger: Ledger,
                 policy: Optional[QuorumPolicy] = None, config: Optional[AHAFConfig] = None,
                 aggregator=None, anchor=None) -> None:
        """`aggregator`: the Identity that signs the records written on behalf of stages 1-5 and the decision; needed
        when the ledger signs every header. `anchor`: a HeadAnchor that receives the head hash after each request."""
        self.aggregator, self.anchor = aggregator, anchor
        self.grounding, self.generators, self.evaluators = grounding, generators, evaluators
        self.approvers, self.verifiers, self.ledger = approvers, verifiers, ledger
        self.policy = policy or QuorumPolicy()
        self.config = config or AHAFConfig()
        self._validate()

    # -------------------------------------------------------------- configuration checks
    def _validate(self) -> None:
        cfg = self.config
        sizes = {len(self.generators), len(self.approvers), len(self.verifiers)}
        if cfg.fusion is None:                  # with fusion, one evaluator per detector family, whatever n is
            sizes.add(len(self.evaluators))
        if len(sizes) != 1 or 0 in sizes or not self.evaluators:
            raise ValueError("stages 4-7 must each have the same number n >= 1 of agents (Fig. 6)")
        if cfg.score_aggregate not in ("median", "median_high"):
            raise ValueError(f"unknown score aggregate {cfg.score_aggregate!r}")
        if cfg.fusion is not None:
            missing = set(cfg.fusion.families) - {e.family for e in self.evaluators}
            if missing:
                raise ValueError(f"the fusion model needs evaluator families {sorted(missing)}")
            if cfg.rescale_components or cfg.verdict_floors:
                raise ValueError("a fused score is already a probability: do not rescale it or add verdict floors")
        if cfg.require_independent_verifiers:
            shared = {v.checker_family for v in self.verifiers} & {e.family for e in self.evaluators}
            if shared:
                raise ValueError(f"verifiers repeat stage 5 detector families {sorted(shared)}")
        if self.ledger.sign_headers:
            if self.aggregator is None or not self.ledger.registry.known(self.aggregator.agent_id):
                raise ValueError("a ledger with signed headers needs a registered aggregator identity")
        ids = [g.model_id for g in self.generators]
        if len(ids) != len(set(ids)):
            raise ValueError("generator model ids must be unique")
        fams = [e.family for e in self.evaluators]
        if self.config.require_distinct_evaluator_families and len(fams) != len(set(fams)):
            raise ValueError("each evaluator should use a different detector family (Section V-C)")
        for a in [*self.evaluators, *self.approvers, *self.verifiers]:
            if not self.ledger.registry.known(a.agent_id):
                raise ValueError(f"agent {a.agent_id} is not registered with the permissioned ledger")
        if self.config.abstention_detector is not None:
            validate_rule(self.config.abstention_rule, len(self.generators))   # raises on a bad rule

    @property
    def n(self) -> int:
        return len(self.generators)

    # -------------------------------------------------------------- helpers
    def _log(self, record_type: str, rid: str, author: str, payload: dict, identity=None) -> None:
        """Agents sign their own records. In a signed-header ledger the aggregator signs all others."""
        if self.ledger.sign_headers:
            self.ledger.append(record_type, rid, author, payload, signer=identity or self.aggregator)
        else:
            self.ledger.append(record_type, rid, author, payload, identity.sign(payload) if identity else None)

    def _score(self, evs: list[Evaluation], claim_status: dict[str, str], group: dict) -> float:
        """Aggregated score of one candidate answer, 0-100."""
        cfg = self.config
        if cfg.fusion is not None:
            # a claim-level evaluator's risk is its share of claims without support; a detector reports F = 100 x risk
            risks = {e.family: min(1.0, (e.components.G + e.components.F) / 100.0) for e in evs}
            return round(100.0 * cfg.fusion.probability(risks, group), 6)
        score = getattr(statistics, cfg.score_aggregate)([e.hrs for e in evs])
        if cfg.rescale_components:
            score = rescaled(score, self.evaluators[0].weights, cfg.rescale_components)
        if cfg.verdict_floors:
            vals = list(claim_status.values())
            score = with_floors(score, vals.count(Verdict.CONTRADICT.value),
                                sum(v in (Verdict.NO_COVERAGE.value, Verdict.UNVERIFIED.value) for v in vals))
        return score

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

    def _audit(self, request_id: str, approvals: int, required: int, candidates: Optional[int] = None) -> list[str]:
        """`candidates` is the number of responses that were scored (all n unless some generators refused)."""
        candidates = self.n if candidates is None else candidates
        findings = []
        ok, problems = self.ledger.verify_new()
        if not ok:
            findings += problems
        counts = self.ledger.count_by_type(request_id)
        if counts.get("RESPONSE", 0) != self.n:
            findings.append(f"expected {self.n} RESPONSE records, found {counts.get('RESPONSE', 0)}")
        expected = len(self.evaluators) * candidates
        if counts.get("EVALUATION", 0) != expected:
            findings.append(f"expected {expected} EVALUATION records, found {counts.get('EVALUATION', 0)}")
        if counts.get("VOTE", 0) != self.n:
            findings.append(f"expected {self.n} VOTE records, found {counts.get('VOTE', 0)}")
        if approvals < required:
            findings.append(f"release recorded with {approvals} approvals, {required} required")
        return findings

    # -------------------------------------------------------------- main flow
    def run(self, req: Request) -> Decision:
        log, rid, cfg = self._log, req.request_id, self.config
        # Stages 1-3: run once, one grounded context
        log("REQUEST", rid, "requester", {"query": req.query, "use_case": req.use_case,
                                                "business_purpose": req.business_purpose,
                                                "declared_risk": req.declared_risk})
        ctx: GroundedContext = self.grounding.ground(req)
        log("CONTEXT", rid, self.grounding.agent_id, {
            "risk_class": ctx.risk_class,
            "documents": [{"doc_id": d.doc_id, "source": d.source} for d in ctx.documents]})

        # Stage 4: n generators, same context
        responses = [g.generate(req, ctx) for g in self.generators]
        detector = self.config.abstention_detector
        for r in responses:
            payload = {"model_id": r.model_id, "text": r.text, "claims": [asdict(c) for c in r.claims]}
            if detector is not None:
                r.abstained = bool(r.abstained or detector.is_abstention(r.text))
                payload["abstained"] = r.abstained
            log("RESPONSE", rid, r.model_id, payload)

        # Refusals. A refusal makes no claim about the sources, so it is not scored. When enough generators
        # refuse, the refusal is the outcome: no answer is selected and nothing is put to approvers or verifiers.
        abstained = [r.model_id for r in responses if r.abstained] if detector is not None else []
        by_risk: dict = {}
        if detector is not None:
            need = required_abstentions(self.config.abstention_rule, self.n, ctx.risk_class)
            # With a risk-based rule the ledger also records which entry applied, so the number can be audited.
            by_risk = ({"risk_class": ctx.risk_class,
                        "abstention_rule": rule_for_risk(self.config.abstention_rule, ctx.risk_class)}
                       if isinstance(self.config.abstention_rule, Mapping) else {})
            if len(abstained) >= need:
                status = Status.RELEASED_ABSTENTION
                log("AGGREGATE", rid, "aggregator", {
                    "abstentions": abstained, "required_abstentions": need, "n": self.n,
                    "selected_model": abstained[0], **by_risk})
                message = self.config.abstention_message
                log("DECISION", rid, "aggregator", {
                    "status": status.value, "selected_model": abstained[0], "abstentions": abstained,
                    "required_abstentions": need, "n": self.n, **by_risk,
                    "reason": f"{len(abstained)} of {self.n} generators refused to answer from the sources"})
                log("FINAL", rid, "aggregator", {"status": status.value, "verifier_confirmations": None,
                                                      "released_text": message})
                return self._decision(rid, status, abstained[0], None, None, None, 0, [], {},
                                      {"generator_calls": self.n, "evaluations": 0, "votes": 0, "attestations": 0},
                                      abstained, message)
        candidates = [r for r in responses if not (detector is not None and r.abstained)]

        # Stage 5: every evaluator assesses every candidate response (n x n when no generator refused), each
        # evaluation signed. The request is passed on so that an evaluator can check the answer against the question.
        by_model: dict[str, list[Evaluation]] = {r.model_id: [] for r in candidates}
        for ev_agent in self.evaluators:
            for r in candidates:
                ev = evaluate_with_request(ev_agent, r, ctx, req)
                payload = {"evaluator": ev.evaluator_id, "family": ev.family, "model_id": ev.model_id,
                           "verdicts": [v.value for v in ev.verdicts], "components": asdict(ev.components),
                           "hrs": ev.hrs}
                log("EVALUATION", rid, ev_agent.agent_id, payload, ev_agent.identity)
                by_model[r.model_id].append(ev)
        order = [r.model_id for r in candidates]
        by_id = {r.model_id: r for r in candidates}
        status_of = {m: self._claim_status(by_id[m], by_model[m]) for m in order}
        same, differ = cfg.same_meaning, {}
        if same is not None:
            differ = disagree_shares({m: by_id[m].text for m in order}, req.query, same)
        refused = len(abstained) / self.n
        median_hrs = {m: self._score(by_model[m], status_of[m][0],
                                     {REFUSED: refused, DISAGREE: differ.get(m, 0.0)}) for m in order}
        limit = cfg.fusion.limit(ctx.risk_class) if cfg.fusion is not None else None
        # number of generators, the author included, that give the same answer in meaning
        support = {m: 1 + round((1 - differ[m]) * (len(order) - 1)) for m in differ}
        if cfg.selection is not None:
            cap = limit if limit is not None else min(getattr(a, "max_hrs", 40.0) for a in self.approvers)
            blocked = {m for m in order if Verdict.CONTRADICT.value in status_of[m][0].values()} if limit is None else set()
            selected_id = cfg.selection.choose(order, median_hrs, cap, blocked, support)
        else:
            selected_id = min(order, key=lambda m: (median_hrs[m], order.index(m)))
        selected = by_id[selected_id]
        claim_status, evaluator_split = status_of[selected_id]
        if limit is not None:
            # the fitted score decides, so the recorded status of the answer's claims follows it
            ok = median_hrs[selected_id] <= limit
            claim_status = {k: (Verdict.SUPPORT if ok else Verdict.NO_COVERAGE).value for k in claim_status}
        disagreements = (self._flag_disagreements(candidates) if same is None else
                         [f"answer|{m}" for m in order
                          if m != selected_id and not same(by_id[m].text, selected.text, req.query)])
        # a refusal below the release rule is disagreement between the generators and is flagged as such
        flagged = sorted(set(disagreements) | set(evaluator_split) | {f"abstention|{m}" for m in abstained})
        agg = median_hrs[selected_id]
        level = risk_level(agg, self.config.bands) if self.config.bands else risk_level(agg)
        aggregate = {"median_hrs": median_hrs, "selected_model": selected_id, "aggregated_hrs": agg,
                     "risk_level": level.value, "claim_status": claim_status, "flagged_claims": flagged}
        if detector is not None:
            aggregate["abstentions"] = abstained
            if by_risk:
                aggregate.update(required_abstentions=need, **by_risk)
        if limit is not None:
            aggregate.update(aggregation="fusion", release_limit=limit, risk_class=ctx.risk_class)
        if support:
            aggregate["same_answer_count"] = support
        log("AGGREGATE", rid, "aggregator", aggregate)

        counts = {"generator_calls": self.n, "evaluations": len(self.evaluators) * len(candidates)}
        rule = self.policy.rules[level]
        required = self.policy.required(level, self.n)
        if required is not None and ctx.risk_class == "high" and self.config.high_risk_min_band_rule:
            floor = QuorumPolicy(rules={level: self.config.high_risk_min_band_rule}).required(level, self.n)
            required = max(required, floor)

        # Table VI: Critical -> block and regenerate; Unacceptable -> block, escalate, record exception
        if required is None:
            status = Status.BLOCKED_ESCALATED if rule == "escalate" else Status.BLOCKED_REGENERATE
            log("DECISION", rid, "aggregator", {"status": status.value, "risk_level": level.value,
                                                     "selected_model": selected_id})
            log("EXCEPTION", rid, "aggregator", {
                "reason": f"HRS {agg:.1f} in {level.value} band", "action": rule,
                "escalated_to": "verifiers" if rule == "escalate" else None})
            return self._decision(rid, status, selected_id, agg, level, None, 0, flagged, claim_status,
                                  {**counts, "votes": 0, "attestations": 0}, abstained)

        # Stage 6: collective approval, k-of-n signed votes, dissent recorded
        evidence = {"risk_class": ctx.risk_class, "limit": limit, "refused_share": refused,
                    "same_answer_count": support.get(selected_id, 1), "answers": len(order)}
        votes = [vote_with_evidence(a, agg, claim_status, flagged, evidence) for a in self.approvers]
        for a, v in zip(self.approvers, votes):
            payload = asdict(v)
            log("VOTE", rid, a.agent_id, payload, a.identity)
        approvals = sum(v.approve for v in votes)
        released = approvals >= required
        status = Status.RELEASED if released else Status.REJECTED
        log("DECISION", rid, "aggregator", {
            "status": status.value, "approvals": approvals, "required": required, "n": self.n,
            "dissent": [asdict(v) for v in votes if not v.approve]})
        counts["votes"] = self.n
        if not released:
            return self._decision(rid, status, selected_id, agg, level, required, approvals, flagged,
                                  claim_status, {**counts, "attestations": 0}, abstained)

        # Stage 7: independent verification of the released response, signed attestations
        audit = self._audit(rid, approvals, required, len(candidates))
        atts = [attest_with_request(v, selected, ctx, audit, req) for v in self.verifiers]
        for vf, at in zip(self.verifiers, atts):
            payload = asdict(at)
            log("ATTESTATION", rid, vf.agent_id, payload, vf.identity)
        confirmed = sum(a.confirmed for a in atts)
        need = {"one": 1, "majority": self.n // 2 + 1, "all": self.n}[self.config.verifier_rule]
        if confirmed < need:
            status = Status.RELEASE_REVOKED
        if confirmed < self.n:
            log("EXCEPTION", rid, "aggregator", {
                "reason": "verifier findings", "confirmed": confirmed, "n": self.n,
                "findings": sorted({f for a in atts for f in a.findings})})
        log("FINAL", rid, "aggregator", {"status": status.value, "verifier_confirmations": confirmed})
        counts["attestations"] = self.n
        return self._decision(rid, status, selected_id, agg, level, required, approvals, flagged,
                              claim_status, counts, abstained,
                              selected.text if status is Status.RELEASED else None)

    def _decision(self, rid, status, selected, agg, level, required, approvals, flagged, claim_status, counts,
                  abstentions=(), released_text=None):
        if released_text is None:
            released_text = self.config.withheld_message
        if self.anchor is not None:
            self.anchor.publish(self.ledger)
        return Decision(rid, status, selected, agg, level, required, approvals, flagged, claim_status, counts,
                        self.ledger.head, list(abstentions), released_text)


def claim_status_from_ledger(ledger: Ledger, request_id: str, claim_keys: list[str]) -> dict[str, str]:
    """Read claim-level status back from the ledger. Any claim whose status is missing is UNVERIFIED (Section V-B)."""
    aggs = ledger.records(request_id, "AGGREGATE")
    stored = aggs[-1].payload["claim_status"] if aggs else {}
    return {k: stored.get(k, Verdict.UNVERIFIED.value) for k in claim_keys}
