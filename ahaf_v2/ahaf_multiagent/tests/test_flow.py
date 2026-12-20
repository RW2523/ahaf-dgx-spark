"""Stages 1-5 of Fig. 6: shared grounding, parallel generation, cross-evaluation, aggregation, flags."""
import pytest

from ahaf import (AHAFConfig, CallableGenerator, Claim, HRSComponents, Identity, ReasoningStep, Response,
                  ScriptedGenerator, Status, build_pipeline)
from ahaf.agents import Evaluator

from conftest import GOOD, INVENTED, WRONG_YEAR
from helpers import FixedEvaluator


def test_untrusted_sources_dropped_and_risk_classified(kb, req):
    p = build_pipeline(kb, [ScriptedGenerator("m1", GOOD)])
    ctx = p.grounding.ground(req)
    assert "D9" not in ctx.doc_ids() and "D1" in ctx.doc_ids()
    req.query += " for a clinical safety review"
    assert p.grounding.ground(req).risk_class == "high"


def test_one_grounded_context_shared_by_all_generators(kb, req):
    seen = []

    def make(mid):
        def fn(r, ctx):
            seen.append((mid, id(ctx), tuple(sorted(ctx.doc_ids()))))
            return Response(mid, "", list(GOOD))
        return CallableGenerator(mid, fn)

    p = build_pipeline(kb, [make("a"), make("b"), make("c")])
    p.run(req)
    assert len(seen) == 3
    assert len({s[1] for s in seen}) == 1, "all generators must receive the same context object"
    assert len(p.ledger.records(req.request_id, "CONTEXT")) == 1


@pytest.mark.parametrize("n", [1, 2, 3])
def test_every_evaluator_assesses_every_response(kb, req, n):
    gens = [ScriptedGenerator(f"m{i}", GOOD) for i in range(n)]
    p = build_pipeline(kb, gens)
    d = p.run(req)
    evs = p.ledger.records(req.request_id, "EVALUATION")
    assert len(evs) == n * n == d.counts["evaluations"]
    pairs = {(b.payload["evaluator"], b.payload["model_id"]) for b in evs}
    assert len(pairs) == n * n


def test_hrs_components_for_unsupported_claims(kb, req):
    p = build_pipeline(kb, [ScriptedGenerator("m1", INVENTED)])
    p.run(req)
    ev = p.ledger.records(req.request_id, "EVALUATION")[0].payload
    # 1 SUPPORT, 2 NO_COVERAGE, 2 claims without a resolving citation
    assert ev["verdicts"] == ["SUPPORT", "NO_COVERAGE", "NO_COVERAGE"]
    assert ev["components"]["G"] == pytest.approx(200 / 3)
    assert ev["components"]["F"] == 0
    assert ev["components"]["C"] == pytest.approx(200 / 3)
    assert ev["hrs"] == pytest.approx(0.4 * 200 / 3 + 0.1 * 200 / 3, abs=1e-5)


def test_reasoning_error_component(kb, req):
    claims = [Claim("AI RMF", "publisher", "NIST", "D1"), Claim("AI RMF", "budget", "$5 million", "D1")]
    gen = ScriptedGenerator("m1", claims, reasoning=[ReasoningStep(premises=(0,), conclusion=1)])
    p = build_pipeline(kb, [gen])
    p.run(req)
    assert p.ledger.records(req.request_id, "EVALUATION")[0].payload["components"]["Q"] == 100.0


def test_median_is_robust_to_one_faulty_evaluator(kb, req):
    gens = [ScriptedGenerator(f"m{i}", GOOD) for i in range(3)]
    p = build_pipeline(kb, gens)
    broken = FixedEvaluator(Identity("evaluator-broken", "evaluator"), family="broken",
                            fixed=HRSComponents(G=100, F=100 * 0, Q=100, C=100))
    p.ledger.registry.register(broken.identity)
    p.evaluators[0] = broken
    d = p.run(req)
    assert d.aggregated_hrs == 0.0, "median of (70, 0, 0) must ignore the faulty evaluator"
    assert d.status is Status.RELEASED


def test_lowest_aggregated_hrs_is_selected(kb, req):
    gens = [ScriptedGenerator("wrong", WRONG_YEAR), ScriptedGenerator("invented", INVENTED),
            ScriptedGenerator("good", GOOD)]
    d = build_pipeline(kb, gens).run(req)
    assert d.selected_model == "good"


def test_cross_model_disagreement_is_flagged(kb, req):
    gens = [ScriptedGenerator("a", GOOD), ScriptedGenerator("b", WRONG_YEAR), ScriptedGenerator("c", GOOD)]
    d = build_pipeline(kb, gens).run(req)
    assert "ai rmf|release year" in d.flagged_claims
    assert "ai rmf|functions" not in d.flagged_claims


def test_evaluator_families_must_differ(kb):
    gens = [ScriptedGenerator("a", GOOD), ScriptedGenerator("b", GOOD)]
    with pytest.raises(ValueError, match="detector family"):
        build_pipeline(kb, gens, evaluator_families=["exact", "exact"])
    build_pipeline(kb, gens, evaluator_families=["exact", "exact"],
                   config=AHAFConfig(require_distinct_evaluator_families=False))


def test_stage_sizes_must_match(kb):
    p = build_pipeline(kb, [ScriptedGenerator("a", GOOD), ScriptedGenerator("b", GOOD)])
    with pytest.raises(ValueError, match="same number"):
        type(p)(p.grounding, p.generators, p.evaluators[:1], p.approvers, p.verifiers, p.ledger)


def test_evaluator_families_differ_in_matching(kb, req):
    ctx = build_pipeline(kb, [ScriptedGenerator("a", GOOD)]).grounding.ground(req)
    c = Claim("AI RMF", "functions", "govern map measure manage", "D1")
    verdicts = {fam: Evaluator(Identity(f"x-{fam}", "evaluator"), family=fam).check_claim(c, ctx).value
                for fam in ("exact", "normalized", "token")}
    assert verdicts == {"exact": "CONTRADICT", "normalized": "SUPPORT", "token": "SUPPORT"}


def test_normalization_keeps_minus_signs(kb, req):
    """Regression: found on the Kaggle RAG dataset ('growth rate is -7.8%' vs context 7.8%)."""
    from ahaf import Document, KnowledgeBase
    kb2 = KnowledgeBase([Document("G", "src", True, (Claim("Acme", "growth rate", "7.8"),
                                                       Claim("Acme", "technology", "cloud-native architecture")))])
    from ahaf import GroundingLayer, ContextValidator
    ctx = GroundingLayer(kb2, ContextValidator()).ground(type(req)("R", "Acme growth rate technology", "u", "p"))
    for fam in ("exact", "normalized", "token"):
        ev = Evaluator(Identity(f"m-{fam}", "evaluator"), family=fam)
        assert ev.check_claim(Claim("Acme", "growth rate", "-7.8"), ctx).value == "CONTRADICT"
        assert ev.check_claim(Claim("Acme", "growth rate", "7.8"), ctx).value == "SUPPORT"
    norm = Evaluator(Identity("m-n2", "evaluator"), family="normalized")
    assert norm.check_claim(Claim("Acme", "technology", "Cloud-Native architecture"), ctx).value == "SUPPORT"
