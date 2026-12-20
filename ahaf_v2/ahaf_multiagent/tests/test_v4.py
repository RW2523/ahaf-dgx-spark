"""Version 4: the stage 5 decision model. It decides without a fitted limit and plugs into the fusion switch."""
import pytest

from ahaf import (AbstentionDetector, AHAFConfig, DecisionModel, FusionModel, PolicyApprover, SelectionPolicy, Status,
                  Verifier, nemotron_decision_scorers)
from ahaf.decision import ANSWER, ANSWER_INSTRUCTIONS, QUESTION, QUESTION_INSTRUCTIONS
from ahaf.text_eval import TextEvaluator
from test_v3 import REFUSE, ask, make


def passing(k, i):
    return Verifier(i, max_hrs=100.0, checker=TextEvaluator(i, family="overlap", overlap_threshold=0.0))


def open_approver(k, i):
    return PolicyApprover(i, max_hrs=100.0)


def pipe(answers, answer_risk, question_risk, risk="medium", model=None, **cfg):
    evs = [(ANSWER, lambda c, q, a: answer_risk[a]), (QUESTION, lambda c, q, a: question_risk)]
    config = AHAFConfig(fusion=model or DecisionModel(), **cfg)
    return make(answers, evaluators=evs, approvers=open_approver, verifiers=passing, config=config, risk=risk)


def test_combined_risk_is_the_mean_or_the_maximum():
    assert DecisionModel().probability({ANSWER: 0.2, QUESTION: 0.6}) == pytest.approx(0.4)
    assert DecisionModel(combine="max").probability({ANSWER: 0.2, QUESTION: 0.6}) == pytest.approx(0.6)
    assert DecisionModel(families=(ANSWER,)).probability({ANSWER: 0.2, QUESTION: 0.9}) == pytest.approx(0.2)


def test_group_features_do_not_move_the_decision():
    m = DecisionModel()
    assert m.probability({ANSWER: 0.1, QUESTION: 0.1}, {"refused_share": 0.75, "disagree_share": 1.0}) == pytest.approx(0.1)


def test_a_missing_or_impossible_risk_raises():
    with pytest.raises(ValueError):
        DecisionModel().probability({ANSWER: 0.1})
    with pytest.raises(ValueError):
        DecisionModel().probability({ANSWER: 1.2, QUESTION: 0.1})


@pytest.mark.parametrize("kw", [dict(families=()), dict(combine="median"), dict(limits={"high": 10.0}),
                                dict(limits={"default": 120.0})])
def test_bad_configurations_are_refused(kw):
    with pytest.raises(ValueError):
        DecisionModel(**kw)


def test_round_trip_and_default_limit():
    m = DecisionModel(limits={"default": 50.0, "high": 20.0}, meta={"judge": "x"})
    back = DecisionModel.from_json(m.to_json())
    assert back == m and back.limit("high") == 20.0 and back.limit("medium") == 50.0 and back.limit(None) == 50.0


def test_releases_below_the_midpoint_without_any_fit():
    a = "The maximum daily dose of aspirin for adults is 4 g."
    d = ask(pipe({"m1": a}, {a: 0.05}, 0.1))
    assert d.status is Status.RELEASED and d.aggregated_hrs == pytest.approx(7.5)


def test_withholds_an_answer_every_model_gives_when_the_document_does_not_answer_the_question():
    """The case the fused check of version 3 let through about half of the time."""
    a = "The maximum daily dose of aspirin for children is 2 g."
    d = ask(pipe({"m1": a, "m2": a, "m3": a, "m4": a}, {a: 0.7}, 0.9), q="What is the maximum daily dose for children?")
    assert d.status is not Status.RELEASED and d.aggregated_hrs == pytest.approx(80.0)


def test_question_level_doubt_alone_can_block_under_max():
    a = "The maximum daily dose of aspirin for adults is 4 g."
    risks = ({"m1": a}, {a: 0.1}, 0.7)
    assert ask(pipe(*risks)).status is Status.RELEASED                                   # mean 40
    assert ask(pipe(*risks, model=DecisionModel(combine="max"))).status is not Status.RELEASED


def test_stricter_limit_for_a_high_risk_request():
    a = "The maximum daily dose of aspirin for adults is 4 g."
    m = DecisionModel(limits={"default": 50.0, "high": 20.0})
    assert ask(pipe({"m1": a}, {a: 0.3}, 0.3, model=m)).status is Status.RELEASED
    assert ask(pipe({"m1": a}, {a: 0.3}, 0.3, model=m, risk="high")).status is not Status.RELEASED


def test_selection_and_refusals_work_as_with_a_fusion_model():
    good, bad = "The maximum daily dose of aspirin for adults is 4 g.", "The maximum daily dose is 40 g."
    p = pipe({"m1": bad, "m2": good, "m3": REFUSE}, {good: 0.1, bad: 0.95}, 0.1,
             abstention_detector=AbstentionDetector(), abstention_rule=2, selection=SelectionPolicy({"m1": 0.9, "m2": 0.5}))
    d = ask(p)
    assert d.status is Status.RELEASED and d.selected_model == "m2"                      # m1 is over the limit


def test_the_pipeline_asks_for_both_families():
    a = "x"
    with pytest.raises(ValueError):
        make({"m1": a}, evaluators=[(ANSWER, lambda c, q, x: 0.1)], config=AHAFConfig(fusion=DecisionModel()))


def test_decision_and_fusion_models_share_the_interface():
    f, d = FusionModel({ANSWER: 1.0, QUESTION: 1.0}, 0.0), DecisionModel()
    for m in (f, d):
        assert set(m.families) == {ANSWER, QUESTION} and 0 <= m.probability({ANSWER: 0.3, QUESTION: 0.3}) <= 1
        assert m.limit("anything") == 50.0


def test_nemotron_scorers_build_the_documented_request():
    seen = []

    def fake(request):
        seen.append(request)
        return {"x": {"noul": 0.8}}
    s = nemotron_decision_scorers(pipe=fake)
    assert s[ANSWER]("ctx", "q?", "ans") == pytest.approx(0.2) and s[QUESTION]("ctx", "q?", "ans") == pytest.approx(0.2)
    assert seen[0] == {"state": {"context": "ctx", "question": "q?", "proposed_answer": "ans"},
                       "questions": {"x": {"type": "noul", "instructions": ANSWER_INSTRUCTIONS}}}
    assert seen[1] == {"state": {"context": "ctx", "question": "q?"},
                       "questions": {"x": {"type": "noul", "instructions": QUESTION_INSTRUCTIONS}}}


# ---------------------------------------------------------------- the decision model as the stage 7 verifier
from ahaf import combined_scorer                      # noqa: E402
from ahaf.detectors import QuestionEvaluator          # noqa: E402


def decision_verifier(answer_risk, question_risk, limit, combine="max"):
    fn = combined_scorer({ANSWER: lambda c, q, a: answer_risk, QUESTION: lambda c, q, a: question_risk}, combine)
    return lambda k, i: Verifier(i, max_hrs=100.0, checker=QuestionEvaluator(i, family="decision", scorer=fn, threshold=limit))


def lenient_stage5(answers, verifiers):
    """A stage 5 that lets every answer through, so only the verifier can stop a release."""
    evs = [("stage5", lambda c, q, a: 0.0)]
    cfg = AHAFConfig(fusion=DecisionModel(families=("stage5",)))
    return make(answers, evaluators=evs, approvers=open_approver, verifiers=verifiers, config=cfg)


def test_combined_scorer_takes_the_maximum_or_the_mean():
    s = {ANSWER: lambda c, q, a: 0.2, QUESTION: lambda c, q, a: 0.6}
    assert combined_scorer(s)("c", "q", "a") == pytest.approx(0.6)
    assert combined_scorer(s, "mean")("c", "q", "a") == pytest.approx(0.4)


def test_combined_scorer_refuses_a_missing_scorer_or_an_unknown_rule():
    with pytest.raises(ValueError):
        combined_scorer({ANSWER: lambda c, q, a: 0.0})
    with pytest.raises(ValueError):
        combined_scorer({ANSWER: lambda c, q, a: 0.0, QUESTION: lambda c, q, a: 0.0}, "min")


def test_the_decision_verifier_confirms_a_release_under_its_limit():
    a = "The maximum daily dose of aspirin for adults is 4 g."
    d = ask(lenient_stage5({"m1": a}, decision_verifier(0.001, 0.004, limit=0.02)))
    assert d.status is Status.RELEASED


def test_the_decision_verifier_revokes_a_release_stage_5_let_through():
    """Version 4 on the DGX Spark: the fused check of stage 5 stays, and the decision model can only take releases away."""
    a = "The maximum daily dose of aspirin for children is 2 g."
    p = lenient_stage5({"m1": a}, decision_verifier(0.001, 0.3, limit=0.02))
    d = ask(p, q="What is the maximum daily dose for children?")
    assert d.status is Status.RELEASE_REVOKED and d.released_text is None
    assert any(b.record_type == "EXCEPTION" and b.payload.get("reason") == "verifier findings" for b in p.ledger.blocks)


def test_request_level_doubt_alone_revokes_under_max_and_not_under_mean():
    a = "The maximum daily dose of aspirin for adults is 4 g."
    assert ask(lenient_stage5({"m1": a}, decision_verifier(0.0, 0.03, limit=0.02))).status is Status.RELEASE_REVOKED
    assert ask(lenient_stage5({"m1": a}, decision_verifier(0.0, 0.03, limit=0.02, combine="mean"))).status is Status.RELEASED
