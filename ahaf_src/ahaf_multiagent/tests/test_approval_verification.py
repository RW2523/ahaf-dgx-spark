"""Stages 6-7: k-of-n collective approval, Table VI actions, independent verification."""
import pytest

from ahaf import (Claim, HRSComponents, Identity, QuorumPolicy, ReasoningStep, RiskLevel, ScriptedGenerator,
                  Status, build_pipeline)

from conftest import GOOD, INVENTED
from helpers import FixedEvaluator


@pytest.mark.parametrize("level,n,expected", [
    (RiskLevel.LOW, 5, 1), (RiskLevel.MODERATE, 5, 3), (RiskLevel.HIGH, 4, 3),
    (RiskLevel.CRITICAL, 5, None), (RiskLevel.UNACCEPTABLE, 5, None)])
def test_default_quorum_rules(level, n, expected):
    assert QuorumPolicy().required(level, n) == expected


def test_unanimity_option_for_critical():
    pol = QuorumPolicy()
    pol.rules[RiskLevel.CRITICAL] = "all"
    assert pol.required(RiskLevel.CRITICAL, 5) == 5


def test_moderate_band_needs_majority_and_dissent_is_recorded(kb, req):
    gens = [ScriptedGenerator(f"m{i}", INVENTED) for i in range(3)]     # HRS 33.3 -> Moderate
    p = build_pipeline(kb, gens)
    p.approvers[0].max_hrs = 20.0                                       # one strict approver dissents
    d = p.run(req)
    assert d.risk_level is RiskLevel.MODERATE
    assert (d.required_approvals, d.approvals, d.status) == (2, 2, Status.RELEASED)
    dec = p.ledger.records(req.request_id, "DECISION")[0].payload
    assert len(dec["dissent"]) == 1 and dec["dissent"][0]["approver_id"] == "approver-1"


def test_quorum_not_reached_rejects(kb, req):
    gens = [ScriptedGenerator(f"m{i}", INVENTED) for i in range(3)]
    p = build_pipeline(kb, gens, approver_limit=20.0)                   # all approvers reject HRS 33.3
    d = p.run(req)
    assert d.status is Status.REJECTED and d.approvals == 0
    assert not p.ledger.records(req.request_id, "ATTESTATION"), "nothing released, nothing to verify"


def test_high_risk_request_raises_minimum_quorum(kb, req):
    req.query += " for patient safety"
    gens = [ScriptedGenerator(f"m{i}", GOOD) for i in range(3)]
    d = build_pipeline(kb, gens).run(req)
    assert d.risk_level is RiskLevel.LOW and d.required_approvals == 2


def test_critical_band_is_blocked_for_regeneration(kb, req):
    invented = [Claim("AI RMF", "budget", "$5 million"), Claim("AI RMF", "staff", "40")]
    steps = [ReasoningStep((0,), 1)]
    gens = [ScriptedGenerator(f"m{i}", invented, reasoning=steps) for i in range(3)]   # G=100,Q=100,C=100 -> 70
    p = build_pipeline(kb, gens)
    d = p.run(req)
    assert d.aggregated_hrs == pytest.approx(70.0)
    assert d.status is Status.BLOCKED_REGENERATE
    assert not p.ledger.records(req.request_id, "VOTE")
    assert p.ledger.records(req.request_id, "EXCEPTION")[0].payload["action"] == "block"


def test_unacceptable_band_is_escalated(kb, req):
    """Reachable only when F comes from a response-level detector (see test_hrs)."""
    gens = [ScriptedGenerator(f"m{i}", GOOD) for i in range(3)]
    p = build_pipeline(kb, gens)
    for i in range(3):
        fe = FixedEvaluator(Identity(f"evaluator-fixed-{i}", "evaluator"), family=f"fixed-{i}",
                            fixed=HRSComponents(G=100, F=100, Q=100, C=100))
        p.ledger.registry.register(fe.identity)
        p.evaluators[i] = fe
    d = p.run(req)
    assert d.status is Status.BLOCKED_ESCALATED
    exc = p.ledger.records(req.request_id, "EXCEPTION")[0].payload
    assert exc["action"] == "escalate" and exc["escalated_to"] == "verifiers"


def test_verifiers_sign_attestations_for_released_response(kb, req):
    gens = [ScriptedGenerator(f"m{i}", GOOD) for i in range(3)]
    p = build_pipeline(kb, gens)
    d = p.run(req)
    atts = p.ledger.records(req.request_id, "ATTESTATION")
    assert d.status is Status.RELEASED and len(atts) == 3
    assert all(b.payload["confirmed"] for b in atts)
    assert all(p.ledger.registry.verify(b.author, b.payload, b.signature) for b in atts)


def test_verifier_findings_raise_exception_and_majority_failure_revokes(kb, req):
    gens = [ScriptedGenerator(f"m{i}", INVENTED) for i in range(3)]     # released at HRS 33.3
    p = build_pipeline(kb, gens)
    p.verifiers[0].max_hrs = 30.0                                       # one verifier objects
    d = p.run(req)
    assert d.status is Status.RELEASED
    assert p.ledger.records(req.request_id, "EXCEPTION")[0].payload["confirmed"] == 2

    p2 = build_pipeline(kb, [ScriptedGenerator(f"m{i}", INVENTED) for i in range(3)], verifier_limit=30.0)
    d2 = p2.run(req)
    assert d2.status is Status.RELEASE_REVOKED
