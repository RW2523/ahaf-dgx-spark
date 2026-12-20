"""Tests for the improvements: HRS calibration, template-free text evaluators, response-level detector plug-in."""
import numpy as np
import pytest

from ahaf import AHAFConfig, Document, HRSComponents, Identity, Request, Response, RiskLevel, Status, risk_level
from ahaf.calibration import band_report, calibrate_bands, fit_weights
from ahaf.detectors import ResponseLevelEvaluator
from ahaf.records import GroundedContext
from ahaf.text_eval import TextEvaluator, claims_from_text

CTX_TEXT = ("Acme Robotics was founded in 2014 in Austin. It reported revenue of $1,250,000 in 2025 and employs "
            "about 300 people. Its main product is the Falcon arm.")


def ctx():
    return GroundedContext("R", "medium", [Document("D", "src", True, (), CTX_TEXT)])


# ------------------------------------------------------------------ calibration
def test_fit_weights_recovers_informative_component():
    rng = np.random.default_rng(0)
    n = 4000
    G, F, Q, C = (rng.uniform(0, 100, n) for _ in range(4))
    p = 1 / (1 + np.exp(-(0.08 * F - 4)))            # only F drives the outcome
    y = rng.uniform(size=n) < p
    fit = fit_weights(np.c_[G, F, Q, C], y)
    assert abs(sum(fit.weights.values()) - 1) < 1e-9
    assert fit.weights["F"] > 0.9
    assert min(fit.weights.values()) >= 0


def test_fit_weights_needs_both_classes():
    with pytest.raises(ValueError):
        fit_weights(np.zeros((10, 4)), np.zeros(10))


def test_calibrated_bands_meet_targets_and_fill_unreachable_range():
    rng = np.random.default_rng(1)
    s = rng.uniform(0, 30, 5000)                      # e.g. response-level F only: HRS <= 30
    y = rng.uniform(size=5000) < s / 30
    bands = calibrate_bands(s, y)
    rep = band_report(s, y, bands)
    targets = {"Low": 0.01, "Moderate": 0.05, "High": 0.20, "Critical": 0.50}
    for r in rep:
        if r["band"] in targets and r["n"]:
            assert r["unacceptable_rate"] <= targets[r["band"]] + 1e-12
    assert sum(r["n"] for r in rep) == 5000
    assert rep[-1]["n"] > 0, "scores above the Critical limit now reach the Unacceptable band"
    assert risk_level(29.9, bands) is RiskLevel.UNACCEPTABLE      # unreachable with the default 81-100 band


def test_pipeline_uses_calibrated_bands(kb, req):
    from ahaf import ScriptedGenerator, build_pipeline
    from conftest import INVENTED
    bands = [(10.0, RiskLevel.LOW), (20.0, RiskLevel.MODERATE), (30.0, RiskLevel.HIGH),
             (32.0, RiskLevel.CRITICAL), (100.0, RiskLevel.UNACCEPTABLE)]
    p = build_pipeline(kb, [ScriptedGenerator("m", INVENTED)], config=AHAFConfig(bands=bands))
    d = p.run(req)                                    # HRS 33.3 -> Unacceptable under these bands
    assert d.risk_level is RiskLevel.UNACCEPTABLE and d.status is Status.BLOCKED_ESCALATED


# ------------------------------------------------------------------ template-free text evaluators
def test_sentence_claims():
    cl = claims_from_text("Acme was founded in 2014. It has 300 staff! Revenue grew 4.5% in 2025.")
    assert [c.value for c in cl] == ["Acme was founded in 2014.", "It has 300 staff!", "Revenue grew 4.5% in 2025."]


@pytest.mark.parametrize("family", ["number", "entity", "overlap"])
def test_text_evaluator_verdicts(family):
    ev = TextEvaluator(Identity(f"t-{family}", "evaluator"), family=family)
    c = ctx()
    v = lambda s: ev.check_claim(claims_from_text(s)[0], c).value
    assert v("Acme Robotics was founded in 2014 in Austin.") == "SUPPORT"
    assert v("Acme Robotics was founded in 2016 in Austin.") == "CONTRADICT"          # wrong number
    assert v("Acme Robotics reported revenue of $1,250,000 in 2025.") == "SUPPORT"     # money normalised
    assert v("Revenue was -1,250,000 dollars.") == "CONTRADICT"                       # sign kept
    assert v("Let me get back to you on that.") == "NO_COVERAGE"                      # non-answer


def test_entity_family_catches_unseen_names():
    ev = TextEvaluator(Identity("t-e", "evaluator"), family="entity")
    claim = claims_from_text("The main product is the Falcon arm, built with Siemens partners.")[0]
    assert ev.check_claim(claim, ctx()).value == "NO_COVERAGE"


def test_text_evaluator_hrs_on_full_answer():
    ev = TextEvaluator(Identity("t-o", "evaluator"), family="overlap")
    good = Response("m", CTX_TEXT, claims_from_text(CTX_TEXT, "D"))
    bad = Response("m", "Acme was founded in 1990. The weather today is pleasant.",
                   claims_from_text("Acme was founded in 1990. The weather today is pleasant.", "D"))
    assert ev.evaluate(good, ctx()).hrs == 0.0
    assert ev.evaluate(bad, ctx()).hrs > 30


# ------------------------------------------------------------------ response-level detector plug-in
def test_response_level_evaluator_maps_risk_to_F():
    ev = ResponseLevelEvaluator(Identity("d", "evaluator"), family="stub", scorer=lambda c, a: 0.8, threshold=0.5)
    r = Response("m", "Acme was founded in 2014. It has 300 staff.", [])
    e = ev.evaluate(r, ctx())
    assert e.components.F == pytest.approx(80.0) and e.hrs == pytest.approx(24.0)
    assert [x.value for x in e.verdicts] == ["CONTRADICT", "CONTRADICT"]
    with pytest.raises(ValueError):
        ResponseLevelEvaluator(Identity("d2", "evaluator"), family="bad", scorer=lambda c, a: 1.5).evaluate(r, ctx())
