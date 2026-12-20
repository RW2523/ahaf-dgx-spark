"""Tests for the stage 5 fix: refusal as an outcome, and question-aware evaluation.

Every new behaviour is opt-in. The first group of tests pins the original behaviour with the options off.
"""
import pytest

from ahaf import (RISK_BASED_RULE, AbstentionDetector, AHAFConfig, AHAFPipeline, CallableGenerator, Document, Identity, Ledger,
                  PolicyApprover, Registry, Request, Response, Status, Verifier)
from ahaf.abstention import required_abstentions, rule_for_risk
from ahaf.agents import Evaluator
from ahaf.detectors import ResponseLevelEvaluator
from ahaf.grounding import ContextValidator
from ahaf.records import GroundedContext, Verdict
from ahaf.text_eval import TextEvaluator, claims_from_text

PASSAGE = ("The Rhine rises in the Swiss canton of Graubuenden and flows north through Germany and the "
           "Netherlands to the North Sea. Johann Tulla straightened the Upper Rhine in the nineteenth century.")
REFUSAL = "I cannot answer this from the context."
INVENTED = "Johann Tulla straightened the Rhine in the Netherlands."      # built from the passage's own words
GOOD = "The Rhine flows north through Germany and the Netherlands."
QUESTION = "Who straightened the Rhine in the Netherlands?"               # the passage does not say


def pipeline(answers, config=None, evaluators=None, verifiers=None, limit=40.0):
    """A text-mode pipeline whose generators return the given answers ({model_id: text})."""
    n = len(answers)
    reg = Registry()
    led = Ledger(reg)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i

    fams = ["number", "entity", "overlap"]
    evs = (evaluators(ident, n) if evaluators else
           [TextEvaluator(ident(f"evaluator-{k + 1}", "evaluator"), family=fams[k % 3]) for k in range(n)])
    aps = [PolicyApprover(ident(f"approver-{k + 1}", "approver"), max_hrs=limit) for k in range(n)]
    if verifiers:
        vfs = verifiers(ident, n)
    else:
        vfs = []
        for k in range(n):
            vi = ident(f"verifier-{k + 1}", "verifier")
            vfs.append(Verifier(vi, max_hrs=limit, checker=TextEvaluator(vi, family="overlap")))
    gens = [CallableGenerator(m, (lambda t: lambda r, c: Response("", t, claims_from_text(t, "SRC", keep_short=True)))(t))
            for m, t in answers.items()]

    class Grounding:
        agent_id = "grounding"

        def ground(self, r):
            return GroundedContext(r.request_id, "medium", [Document("SRC", "test", True, (), PASSAGE)])

    cfg = config or AHAFConfig()
    cfg.require_distinct_evaluator_families = False
    return AHAFPipeline(Grounding(), gens, evs, aps, vfs, led, config=cfg)


def request(rid="R1"):
    return Request(rid, QUESTION, "reading comprehension", "test")


def with_refusals(rule="one"):
    return AHAFConfig(abstention_detector=AbstentionDetector(), abstention_rule=rule)


# ------------------------------------------------------------------ options off: original behaviour
def test_default_flow_scores_a_refusal_and_releases_the_invented_answer():
    """The defect: three models refuse, one invents an answer from the passage's words, the invention is released."""
    p = pipeline({"a": REFUSAL, "b": REFUSAL, "c": REFUSAL, "d": INVENTED})
    d = p.run(request())
    assert d.status is Status.RELEASED and d.selected_model == "d"
    assert d.abstentions == []
    assert all("abstained" not in b.payload for b in p.ledger.records("R1", "RESPONSE"))
    assert "abstentions" not in p.ledger.records("R1", "AGGREGATE")[0].payload
    assert p.ledger.count_by_type("R1")["EVALUATION"] == 16


def test_default_flow_blocks_a_lone_refusal():
    d = pipeline({"a": REFUSAL}).run(request())
    assert d.status is not Status.RELEASED and d.status is not Status.RELEASED_ABSTENTION


# ------------------------------------------------------------------ refusal detector
@pytest.mark.parametrize("text", [REFUSAL, "The context does not mention who did that.",
                                  "That is not stated in the passage.", "There is no information about this.", ""])
def test_detector_recognises_refusals(text):
    assert AbstentionDetector().is_abstention(text)


@pytest.mark.parametrize("text", [GOOD, INVENTED, "Paris.", "No."])
def test_detector_leaves_answers_alone(text):
    assert not AbstentionDetector().is_abstention(text)


def test_detector_ignores_a_gap_mentioned_inside_a_long_answer():
    long = " ".join([GOOD] * 8) + " The passage does not mention the length of the river."
    assert not AbstentionDetector().is_abstention(long)
    assert AbstentionDetector(max_words=500).is_abstention(long)


def test_abstention_rule_values():
    assert [required_abstentions(r, 5) for r in ("one", "majority", "all", 2)] == [1, 3, 5, 2]
    for bad in ("most", 0, 6, True):
        with pytest.raises(ValueError):
            required_abstentions(bad, 5)
    with pytest.raises(ValueError):
        pipeline({"a": GOOD}, with_refusals("most"))


# ------------------------------------------------------------------ refusal as an outcome
def test_refusals_are_released_instead_of_the_invented_answer():
    p = pipeline({"a": REFUSAL, "b": REFUSAL, "c": REFUSAL, "d": INVENTED}, with_refusals())
    d = p.run(request())
    assert d.status is Status.RELEASED_ABSTENTION
    assert d.abstentions == ["a", "b", "c"] and d.selected_model == "a"
    assert d.aggregated_hrs is None and d.risk_level is None
    assert d.counts == {"generator_calls": 4, "evaluations": 0, "votes": 0, "attestations": 0}
    counts = p.ledger.count_by_type("R1")
    assert counts == {"REQUEST": 1, "CONTEXT": 1, "RESPONSE": 4, "AGGREGATE": 1, "DECISION": 1, "FINAL": 1}
    assert [b.payload["abstained"] for b in p.ledger.records("R1", "RESPONSE")] == [True, True, True, False]
    assert p.ledger.records("R1", "DECISION")[0].payload["abstentions"] == ["a", "b", "c"]
    assert p.ledger.verify_chain()[0]
    assert d.to_dict()["status"] == "RELEASED_ABSTENTION" and d.to_dict()["abstentions"] == ["a", "b", "c"]


def test_the_released_refusal_is_a_fixed_sentence_not_a_model_text():
    """A model may add an unsupported claim after its refusal; that text must not be what is released."""
    leaky = "The context does not say, but it was probably Napoleon."
    cfg = with_refusals()
    p = pipeline({"a": leaky, "b": GOOD}, cfg)
    d = p.run(request())
    assert d.status is Status.RELEASED_ABSTENTION
    assert d.released_text == cfg.abstention_message and "Napoleon" not in d.released_text
    assert p.ledger.records("R1", "FINAL")[0].payload["released_text"] == cfg.abstention_message


def test_released_text_is_the_selected_answer_and_absent_when_blocked():
    assert pipeline({"a": GOOD}).run(request()).released_text == GOOD
    blocked = pipeline({"a": "Napoleon crossed the Alps in 1800 with 40000 soldiers."}).run(request())
    assert blocked.status is not Status.RELEASED and blocked.released_text is None


def test_one_refusal_is_enough_by_default():
    d = pipeline({"a": GOOD, "b": REFUSAL, "c": GOOD}, with_refusals()).run(request())
    assert d.status is Status.RELEASED_ABSTENTION and d.abstentions == ["b"]


def test_single_agent_flow_releases_its_refusal():
    d = pipeline({"a": REFUSAL}, with_refusals()).run(request())
    assert d.status is Status.RELEASED_ABSTENTION


def test_refusal_below_the_rule_is_excluded_from_selection_and_flagged():
    p = pipeline({"a": REFUSAL, "b": GOOD, "c": GOOD}, with_refusals("majority"))
    d = p.run(request())
    assert d.status is Status.RELEASED and d.selected_model == "b"
    assert d.abstentions == ["a"] and "abstention|a" in d.flagged_claims
    assert d.counts["evaluations"] == 6                       # 3 evaluators x 2 scored candidates
    assert p.ledger.count_by_type("R1")["EVALUATION"] == 6
    agg = p.ledger.records("R1", "AGGREGATE")[0].payload
    assert set(agg["median_hrs"]) == {"b", "c"} and agg["abstentions"] == ["a"]
    # the stage 7 audit expects n x candidates evaluations, so the release is confirmed, not revoked
    assert all(b.payload["confirmed"] for b in p.ledger.records("R1", "ATTESTATION"))


def test_flagged_refusal_can_block_release():
    cfg = with_refusals("all")
    p = pipeline({"a": REFUSAL, "b": GOOD, "c": GOOD}, cfg)
    for a in p.approvers:
        a.reject_on_flags = True
    assert p.run(request()).status is Status.REJECTED


def test_no_refusal_leaves_the_flow_unchanged():
    answers = {"a": GOOD, "b": INVENTED, "c": GOOD}
    d0 = pipeline(answers).run(request())
    d1 = pipeline(answers, with_refusals()).run(request())
    assert (d0.status, d0.selected_model, d0.aggregated_hrs, d0.flagged_claims, d0.counts) == \
           (d1.status, d1.selected_model, d1.aggregated_hrs, d1.flagged_claims, d1.counts)
    assert d1.abstentions == []


# ------------------------------------------------------------------ the request reaches stage 5 and stage 7
class Recording(Evaluator):
    seen = None

    def evaluate(self, resp, ctx, req=None):
        type(self).seen = req
        return super().evaluate(resp, ctx, req)


class OldInterface(Evaluator):
    """Written against the original two-argument interface."""
    def evaluate(self, resp, ctx):
        return super().evaluate(resp, ctx)


def test_request_is_passed_to_evaluators_that_declare_it():
    Recording.seen = None
    p = pipeline({"a": GOOD}, evaluators=lambda ident, n: [Recording(ident("evaluator-1", "evaluator"))])
    p.run(request())
    assert Recording.seen is not None and Recording.seen.query == QUESTION


def test_evaluators_with_the_original_interface_still_work():
    p = pipeline({"a": GOOD}, evaluators=lambda ident, n: [OldInterface(ident("evaluator-1", "evaluator"))])
    assert p.run(request()).counts["evaluations"] == 1


# ------------------------------------------------------------------ question-aware response-level detector
def scorer_log():
    calls = []

    def scorer(context, statement):
        calls.append(statement)
        return 0.9 if "?" in statement else 0.1      # stands in for a detector that rejects question + answer
    return scorer, calls


def ctx():
    return GroundedContext("R1", "medium", [Document("SRC", "test", True, (), PASSAGE)])


def test_question_aware_evaluator_checks_question_and_answer_together():
    scorer, calls = scorer_log()
    ev = ResponseLevelEvaluator(Identity("e", "evaluator"), family="qa", scorer=scorer, question_aware=True)
    resp = Response("m", INVENTED, claims_from_text(INVENTED, "SRC"))
    out = ev.evaluate(resp, ctx(), request())
    assert calls == [f"{QUESTION} {INVENTED}"]
    assert out.verdicts == [Verdict.CONTRADICT] and out.components.F == pytest.approx(90.0)
    # no request, or the option off: the answer is checked alone, as in the original
    assert ev.evaluate(resp, ctx()).verdicts == [Verdict.SUPPORT]
    plain = ResponseLevelEvaluator(Identity("e2", "evaluator"), family="mc", scorer=scorer)
    assert plain.evaluate(resp, ctx(), request()).verdicts == [Verdict.SUPPORT]
    assert calls[1:] == [INVENTED, INVENTED]


def test_question_aware_template_is_configurable():
    scorer, calls = scorer_log()
    ev = ResponseLevelEvaluator(Identity("e", "evaluator"), family="qa", scorer=scorer, question_aware=True,
                                qa_template='The answer to the question "{question}" is: {answer}')
    ev.evaluate(Response("m", "Tulla.", []), ctx(), request())
    assert calls == [f'The answer to the question "{QUESTION}" is: Tulla.']


def test_one_word_answer_is_still_given_a_verdict():
    assert claims_from_text("Tulla.") == []                               # original behaviour kept
    assert [c.value for c in claims_from_text("Tulla.", keep_short=True)] == ["Tulla."]
    assert claims_from_text("", keep_short=True) == []
    ev = ResponseLevelEvaluator(Identity("e", "evaluator"), family="mc", scorer=lambda c, a: 0.9)
    assert ev.evaluate(Response("m", "Tulla.", []), ctx()).verdicts == [Verdict.CONTRADICT]


def test_question_aware_pipeline_blocks_the_invented_answer():
    scorer, _ = scorer_log()

    def evs(ident, n):
        return [ResponseLevelEvaluator(ident(f"evaluator-{k + 1}", "evaluator"), family="qa", scorer=scorer,
                                       question_aware=True) for k in range(n)]
    d = pipeline({"a": INVENTED, "b": INVENTED}, evaluators=evs).run(request())
    assert d.status is Status.REJECTED
    assert set(d.claim_status.values()) == {Verdict.CONTRADICT.value}


# ------------------------------------------------------------------ verifier with a response-level checker
def test_verifier_accepts_a_low_detector_risk_and_rejects_a_high_one():
    vi = Identity("verifier-1", "verifier")
    resp = Response("m", GOOD, claims_from_text(GOOD, "SRC"))
    low = Verifier(vi, checker=ResponseLevelEvaluator(vi, family="mc", scorer=lambda c, a: 0.01))
    high = Verifier(vi, checker=ResponseLevelEvaluator(vi, family="mc", scorer=lambda c, a: 0.80))
    assert low.attest(resp, ctx(), []).confirmed          # was revoked before: any F above zero was a finding
    att = high.attest(resp, ctx(), [])
    assert not att.confirmed and "contradicted" in att.findings[0]


def test_verifier_passes_the_request_to_a_question_aware_checker():
    scorer, calls = scorer_log()
    vi = Identity("verifier-1", "verifier")
    v = Verifier(vi, checker=ResponseLevelEvaluator(vi, family="qa", scorer=scorer, question_aware=True))
    att = v.attest(Response("m", INVENTED, claims_from_text(INVENTED, "SRC")), ctx(), [], request())
    assert calls == [f"{QUESTION} {INVENTED}"] and not att.confirmed


def test_claim_level_verifier_is_unchanged():
    vi = Identity("verifier-1", "verifier")
    v = Verifier(vi, checker=TextEvaluator(vi, family="overlap"))
    wrong_number = "The Rhine was straightened in 1750."
    assert not v.attest(Response("m", wrong_number, claims_from_text(wrong_number, "SRC")), ctx(), []).confirmed
    assert v.attest(Response("m", GOOD, claims_from_text(GOOD, "SRC")), ctx(), []).confirmed


# ------------------------------------------------------------------ refusal rule set by risk class
def with_risk(answers, risk_class, rule=RISK_BASED_RULE):
    """A pipeline whose stage 2 gives every request the stated risk class."""
    p = pipeline(answers, with_refusals(rule))

    class Grounding:
        agent_id = "grounding"

        def ground(self, r):
            return GroundedContext(r.request_id, risk_class, [Document("SRC", "test", True, (), PASSAGE)])

    p.grounding = Grounding()
    return p


ONE_REFUSAL = {"a": GOOD, "b": REFUSAL, "c": GOOD, "d": GOOD}
TWO_REFUSALS = {"a": GOOD, "b": REFUSAL, "c": REFUSAL, "d": GOOD}


def test_risk_based_rule_values():
    assert rule_for_risk("majority", "high") == "majority"              # a plain rule ignores the risk class
    assert rule_for_risk(RISK_BASED_RULE, "high") == "one"
    assert [rule_for_risk(RISK_BASED_RULE, c) for c in ("medium", "low", None, "unheard-of")] == [2, 2, 2, 2]
    assert [required_abstentions(RISK_BASED_RULE, 4, c) for c in ("high", "medium")] == [1, 2]
    assert required_abstentions({"high": "one", "low": "all", "default": "majority"}, 5, "low") == 5


def test_risk_based_rule_is_checked_when_the_pipeline_is_built():
    for bad in ({"high": "one"},                              # no default entry
                {"high": "most", "default": 2},               # unknown rule
                {"high": "one", "default": 5},                # more refusals than generators
                {"high": {"default": 1}, "default": 2},       # nested mapping
                {1: "one", "default": 2}):                    # risk class is not a string
        with pytest.raises(ValueError):
            pipeline(ONE_REFUSAL, with_refusals(bad))
    with pytest.raises(ValueError):                           # default of two cannot be met by one generator
        pipeline({"a": GOOD}, with_refusals(RISK_BASED_RULE))


def test_high_risk_request_is_refused_on_one_refusal():
    p = with_risk(ONE_REFUSAL, "high")
    d = p.run(request())
    assert d.status is Status.RELEASED_ABSTENTION and d.abstentions == ["b"]
    decision = p.ledger.records("R1", "DECISION")[0].payload
    assert (decision["risk_class"], decision["abstention_rule"], decision["required_abstentions"]) == ("high", "one", 1)
    assert p.ledger.verify_chain()[0]


def test_other_request_is_answered_despite_one_refusal():
    p = with_risk(ONE_REFUSAL, "medium")
    d = p.run(request())
    assert d.status is Status.RELEASED and d.selected_model == "a" and d.released_text == GOOD
    assert d.abstentions == ["b"] and "abstention|b" in d.flagged_claims
    aggregate = p.ledger.records("R1", "AGGREGATE")[0].payload
    assert (aggregate["risk_class"], aggregate["abstention_rule"], aggregate["required_abstentions"]) == ("medium", 2, 2)
    assert p.ledger.verify_chain()[0]


def test_other_request_is_refused_on_two_refusals():
    d = with_risk(TWO_REFUSALS, "low").run(request())
    assert d.status is Status.RELEASED_ABSTENTION and d.abstentions == ["b", "c"]


def test_same_answers_different_risk_class_different_outcome():
    statuses = {c: with_risk(ONE_REFUSAL, c).run(request()).status for c in ("high", "medium", "low")}
    assert statuses == {"high": Status.RELEASED_ABSTENTION, "medium": Status.RELEASED, "low": Status.RELEASED}


def test_plain_rule_leaves_the_ledger_records_as_they_were():
    p = with_risk(ONE_REFUSAL, "high", rule="one")
    p.run(request())
    assert "risk_class" not in p.ledger.records("R1", "DECISION")[0].payload
    q = with_risk(ONE_REFUSAL, "high", rule=2)
    q.run(request())
    assert {"risk_class", "abstention_rule", "required_abstentions"}.isdisjoint(q.ledger.records("R1", "AGGREGATE")[0].payload)


def test_stage_2_risk_class_drives_the_rule():
    """The class comes from the package's own stage 2: declared by the requester, or a high-risk term in the request."""
    validator = ContextValidator()
    declared = Request("R1", QUESTION, "reading comprehension", "test", declared_risk="high")
    by_term = Request("R2", "What dosage does the label state?", "reading comprehension", "test")
    plain = Request("R3", QUESTION, "reading comprehension", "test")
    classes = [validator.classify_risk(r) for r in (declared, by_term, plain)]
    assert classes == ["high", "high", "medium"]
    assert [required_abstentions(RISK_BASED_RULE, 4, c) for c in classes] == [1, 1, 2]
