"""Stage 8: single permissioned, hash-chained ledger."""
import copy

import pytest

from ahaf import (Identity, Ledger, LedgerError, Registry, Request, ScriptedGenerator, Status, Verdict,
                  build_pipeline, claim_status_from_ledger)

from conftest import GOOD, WRONG_YEAR


def _run(kb, req, n=3):
    p = build_pipeline(kb, [ScriptedGenerator(f"m{i}", GOOD) for i in range(n)])
    return p, p.run(req)


def test_all_records_of_one_decision_in_one_chain(kb, req):
    p, d = _run(kb, req)
    counts = p.ledger.count_by_type(req.request_id)
    assert counts == {"REQUEST": 1, "CONTEXT": 1, "RESPONSE": 3, "EVALUATION": 9, "AGGREGATE": 1,
                      "VOTE": 3, "DECISION": 1, "ATTESTATION": 3, "FINAL": 1}
    assert p.ledger.verify_chain() == (True, [])
    assert d.ledger_head == p.ledger.head


def test_two_requests_share_the_same_ledger(kb, req):
    p, _ = _run(kb, req)
    p.run(Request("REQ-2", "Which body publishes the AI RMF?", "qa", "brief"))
    ids = [b.request_id for b in p.ledger.blocks]
    assert ids.count("REQ-1") > 0 and ids.count("REQ-2") > 0
    assert p.ledger.verify_chain()[0]


def test_tampering_with_a_record_is_detected(kb, req):
    p, _ = _run(kb, req)
    vote = p.ledger.records(req.request_id, "VOTE")[0]
    vote.payload["approve"] = not vote.payload["approve"]
    ok, problems = p.ledger.verify_chain()
    assert not ok
    assert any("does not match its hash" in x for x in problems)
    assert any("signature check failed" in x for x in problems)


def test_rewriting_hash_does_not_hide_tampering(kb, req):
    """Re-hashing a modified block breaks the link from the next block."""
    from ahaf.crypto import canonical, sha256
    p, _ = _run(kb, req)
    b = p.ledger.records(req.request_id, "RESPONSE")[0]
    b.payload["text"] = "edited after the fact"
    b.hash = sha256(canonical(b.header()))
    ok, problems = p.ledger.verify_chain()
    assert not ok and any("prev_hash" in x for x in problems)


def test_removed_or_reordered_blocks_are_detected(kb, req):
    p, _ = _run(kb, req)
    blocks = copy.deepcopy(p.ledger.blocks)
    del blocks[5]
    p.ledger.extend_from(blocks)
    assert not p.ledger.verify_chain()[0]


def test_only_registered_agents_with_valid_signatures_may_write():
    reg = Registry()
    good = Identity("approver-1", "approver")
    reg.register(good)
    L = Ledger(reg)
    payload = {"approver_id": "approver-1", "approve": True, "reason": "ok"}
    L.append("VOTE", "R", "approver-1", payload, good.sign(payload))
    with pytest.raises(LedgerError, match="not a registered agent"):
        outsider = Identity("approver-x", "approver")
        L.append("VOTE", "R", "approver-x", payload, outsider.sign(payload))
    with pytest.raises(LedgerError, match="invalid signature"):
        forged = dict(payload, approve=False)
        L.append("VOTE", "R", "approver-1", forged, good.sign(payload))
    with pytest.raises(ValueError):
        reg.register(Identity("approver-1", "approver"))


def test_missing_claim_status_is_treated_as_unverified(kb, req):
    p, _ = _run(kb, req)
    keys = ["ai rmf|functions", "ai rmf|release year", "ai rmf|never-recorded"]
    st = claim_status_from_ledger(p.ledger, req.request_id, keys)
    assert st["ai rmf|functions"] == Verdict.SUPPORT.value
    assert st["ai rmf|never-recorded"] == Verdict.UNVERIFIED.value
    assert claim_status_from_ledger(p.ledger, "UNKNOWN", keys) == {k: "UNVERIFIED" for k in keys}


def test_single_agent_n1_is_the_fig5_flow(kb, req):
    p, d = _run(kb, req, n=1)
    assert d.counts == {"generator_calls": 1, "evaluations": 1, "votes": 1, "attestations": 1}
    assert d.status is Status.RELEASED


def test_multi_agent_recovers_where_single_agent_fails(kb, req):
    single = build_pipeline(kb, [ScriptedGenerator("only", WRONG_YEAR)]).run(req)
    multi = build_pipeline(kb, [ScriptedGenerator("a", WRONG_YEAR), ScriptedGenerator("b", GOOD),
                                ScriptedGenerator("c", GOOD)]).run(req)
    assert single.status is Status.REJECTED          # contradicted claim blocks the only candidate
    assert multi.status is Status.RELEASED and multi.selected_model == "b"


def test_incremental_check_and_full_audit(kb, req):
    p, _ = _run(kb, req)                       # the verifiers ran verify_new() during the request
    assert p.ledger.verify_new() == (True, [])
    p.ledger.blocks[0].payload["query"] = "changed"
    assert p.ledger.verify_new()[0]            # incremental check only covers new blocks
    assert not p.ledger.verify_chain()[0]      # the full audit still catches the old change
