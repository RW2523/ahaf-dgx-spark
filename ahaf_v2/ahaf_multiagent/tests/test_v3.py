"""Version 3: recommendations 2-10 of the evaluation, each tested on the failure that motivated it."""
import json

import pytest

from ahaf import (AbstentionDetector, AHAFConfig, AHAFPipeline, CallableGenerator, Claim, Document, EvidenceApprover,
                  FusionModel, HeadAnchor, Identity, Ledger, LedgerError, PolicyApprover, ProcessIdentity, Registry,
                  Request, Response, SameMeaning, SelectionPolicy, Status, Verdict, Verifier, fit_fusion, release_limit)
from ahaf.abstention import parse_flagged_answer
from ahaf.agreement import disagree_shares
from ahaf.crypto import canonical, sha256
from ahaf.detectors import QuestionEvaluator, ResponseLevelEvaluator
from ahaf.fusion import DISAGREE, REFUSED
from ahaf.grounding import ContextValidator
from ahaf.hrs import reachable_max, rescaled, with_floors
from ahaf.records import GroundedContext
from ahaf.report import at_coverage, outcome_table, paired_bootstrap, risk_coverage
from ahaf.risk import ClassifierContextValidator
from ahaf.structured import StructuredEvaluator
from ahaf.text_eval import TextEvaluator, claims_from_text

PASSAGE = ("Aspirin is a nonsteroidal anti-inflammatory drug. The maximum daily dose of aspirin for adults is 4 g. "
           "Aspirin is taken by mouth.")
REFUSE = "I cannot answer this from the context."


def make(answers, evaluators=None, approvers=None, verifiers=None, config=None, risk="medium", sign=False, anchor=False,
         context=PASSAGE, path=None):
    """A pipeline over fixed answers {model: text}. evaluators: list of family -> scorer(context, question, answer)."""
    n = len(answers)
    reg = Registry()
    led = Ledger(reg, sign_headers=sign, path=path)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i
    agg = ident("aggregator", "aggregator")
    gens = [CallableGenerator(m, (lambda a: lambda r, c: Response("", a, claims_from_text(a, "SRC", keep_short=True)))(a))
            for m, a in answers.items()]
    if evaluators is None:
        evs = [TextEvaluator(ident(f"e{k}", "evaluator"), family=["number", "entity", "overlap"][k % 3]) for k in range(n)]
    else:
        evs = [QuestionEvaluator(ident(f"e-{f}", "evaluator"), family=f, scorer=fn) for f, fn in evaluators]
    aps = [(approvers or (lambda k, i: PolicyApprover(i)))(k, ident(f"a{k}", "approver")) for k in range(n)]
    vfs = [(verifiers or (lambda k, i: Verifier(i)))(k, ident(f"v{k}", "verifier")) for k in range(n)]
    cfg = config or AHAFConfig()
    cfg.require_distinct_evaluator_families = False

    class G:
        agent_id = "g"

        def ground(self, r):
            return GroundedContext(r.request_id, risk, [Document("SRC", "s", True, (), context)])
    anc = HeadAnchor(ident("witness", "witness"), reg) if anchor else None
    return AHAFPipeline(G(), gens, evs, aps, vfs, led, config=cfg, aggregator=agg, anchor=anc)


def ask(p, rid="R1", q="What is the maximum daily dose of aspirin?"):
    return p.run(Request(rid, q, "test", "test"))


# ------------------------------------------------------------------------------------------------ rec. 4: fusion
MODEL = FusionModel({"weak": 0.1, "strong": 1.5, REFUSED: 4.0, DISAGREE: 1.0}, -1.0, {"default": 30.0, "high": 5.0})


def passing(k, i):
    return Verifier(i, max_hrs=100.0, checker=TextEvaluator(i, family="overlap", overlap_threshold=0.0))


def lax(k, i):
    return PolicyApprover(i, max_hrs=100.0)


def test_fusion_follows_the_strong_detector_where_the_median_does_not():
    assert MODEL.probability({"weak": 0.0, "strong": 0.99}) > 0.9
    assert MODEL.probability({"weak": 0.99, "strong": 0.01}) < 0.05


def test_fusion_needs_every_family_it_was_fitted_on():
    with pytest.raises(ValueError, match="strong"):
        MODEL.probability({"weak": 0.5})
    with pytest.raises(ValueError, match="strong"):
        make({"m": "4 g"}, evaluators=[("weak", lambda c, q, a: 0.1)], config=AHAFConfig(fusion=MODEL))


def test_fusion_reaches_the_whole_score_range_and_round_trips():
    assert MODEL.probability({"weak": 1, "strong": 1}, {REFUSED: 1}) > 0.99
    assert MODEL.probability({"weak": 0, "strong": 0}) < 0.01
    assert FusionModel.from_json(MODEL.to_json()) == MODEL


def test_fused_gate_blocks_an_answer_that_every_model_gives():
    """The failure left over by the stage 5 fix: no model refuses, all give an answer the source does not hold."""
    bad = {m: "The maximum daily dose of ibuprofen is 4 g." for m in ("m1", "m2", "m3")}
    sig = [("weak", lambda c, q, a: 0.1), ("strong", lambda c, q, a: 0.97)]
    cfg = AHAFConfig(fusion=MODEL, abstention_detector=AbstentionDetector(), abstention_rule="all",
                     withheld_message="No verified answer.")
    d = ask(make(bad, sig, lax, passing, cfg))
    assert d.status in (Status.REJECTED, Status.BLOCKED_ESCALATED, Status.BLOCKED_REGENERATE)
    assert d.released_text == "No verified answer."


def test_fused_gate_releases_and_records_the_limit():
    sig = [("weak", lambda c, q, a: 0.4), ("strong", lambda c, q, a: 0.02)]
    p = make({"m1": "4 g", "m2": "The dose is 4 g."}, sig, lax, passing, AHAFConfig(fusion=MODEL))
    d = ask(p)
    assert d.status is Status.RELEASED and d.released_text in ("4 g", "The dose is 4 g.")
    agg = p.ledger.records("R1", "AGGREGATE")[0].payload
    assert agg["aggregation"] == "fusion" and agg["release_limit"] == 30.0
    assert p.ledger.count_by_type("R1")["EVALUATION"] == 4        # two families x two answers, n = 2
    assert p.ledger.verify_chain()[0]


def test_fusion_limit_depends_on_the_risk_class():
    sig = [("weak", lambda c, q, a: 0.5), ("strong", lambda c, q, a: 0.2)]          # about 4% and 11%
    score = 100 * MODEL.probability({"weak": 0.5, "strong": 0.35})
    assert 5 < score < 30
    sig = [("weak", lambda c, q, a: 0.5), ("strong", lambda c, q, a: 0.35)]
    assert ask(make({"m1": "4 g"}, sig, lax, passing, AHAFConfig(fusion=MODEL))).status is Status.RELEASED
    assert ask(make({"m1": "4 g"}, sig, lax, passing, AHAFConfig(fusion=MODEL), risk="high")).status is Status.REJECTED


def test_a_refusing_model_raises_the_fused_score():
    sig = [("weak", lambda c, q, a: 0.3), ("strong", lambda c, q, a: 0.2)]

    def run(answers):
        cfg = AHAFConfig(fusion=MODEL, abstention_detector=AbstentionDetector(), abstention_rule="all")
        return ask(make(answers, sig, lax, passing, cfg)).aggregated_hrs
    assert run({"m1": "4 g", "m2": REFUSE}) > run({"m1": "4 g", "m2": "4 g"})


def test_fit_fusion_recovers_the_informative_detector_and_never_goes_negative():
    import random
    rng = random.Random(0)
    y = [rng.random() < 0.4 for _ in range(600)]
    good = [min(1, max(0, (0.8 if v else 0.2) + rng.gauss(0, 0.15))) for v in y]
    noise = [rng.random() for _ in y]
    inverted = [1 - g for g in good]
    m = fit_fusion({"good": good, "noise": noise, "inverted": inverted}, {}, y)
    assert m.weights["good"] > 5 * m.weights["noise"] and m.weights["inverted"] == 0.0


def test_equal_detector_weights():
    y = [0, 1] * 100
    a, b = [0.2, 0.8] * 100, [0.4, 0.5] * 99 + [0.6, 0.3]
    m = fit_fusion({"a": a, "b": b}, {REFUSED: [0.0, 0.5] * 100}, y, equal_detectors=True)
    assert m.weights["a"] == m.weights["b"] > 0 and m.weights[REFUSED] > 0


def test_release_limit_meets_its_bound():
    s = list(range(100))
    u = [0] * 70 + [1] * 30
    t = release_limit(s, u, 0.05)
    assert t is not None and 58 <= t <= 71
    assert release_limit(s, [1] * 100, 0.05) is None
    g = release_limit(s, u, 0.05, grid=list(range(0, 101, 10)))      # corrected for eleven looks: stricter
    assert g is None or g <= t
    assert release_limit(list(range(1000)), [0] * 700 + [1] * 300, 0.05, grid=[200, 500, 900]) == 500


# ------------------------------------------------------------------------------------------------ rec. 2: selection
def test_selection_prefers_the_reliable_model_among_answers_that_pass():
    pol = SelectionPolicy({"weak": 0.5, "strong": 0.9})
    assert pol.choose(["weak", "strong"], {"weak": 0.0, "strong": 10.0}, 40) == "strong"
    assert pol.choose(["weak", "strong"], {"weak": 0.0, "strong": 50.0}, 40) == "weak"
    assert pol.choose(["weak", "strong"], {"weak": 0.0, "strong": 10.0}, 40, blocked={"strong"}) == "weak"
    assert pol.choose(["weak", "strong"], {"weak": 90.0, "strong": 80.0}, 40) == "strong"     # none passes


def test_selection_in_the_pipeline():
    ans = {"weak": "Aspirin is taken by mouth.", "strong": "The maximum daily dose of aspirin for adults is 4 g."}
    assert ask(make(ans)).selected_model == "weak"                         # a tie goes to list order
    cfg = AHAFConfig(selection=SelectionPolicy({"weak": 0.6, "strong": 0.9}))
    assert ask(make(ans, config=cfg)).selected_model == "strong"


def test_minimum_agreement():
    same = SameMeaning()
    ans = {"a": "The maximum daily dose of aspirin for adults is 4 g.", "b": "Aspirin is taken by mouth.",
           "c": "4 g"}
    cfg = AHAFConfig(selection=SelectionPolicy({"b": 0.9}, min_agreement=2), same_meaning=same)
    d = ask(make(ans, config=cfg))
    assert d.selected_model in ("a", "c") and "answer|b" in d.flagged_claims


# ------------------------------------------------------------------------------------------------ rec. 3: unsupported claims
def mixed(n_good, n_bad):
    good = "The maximum daily dose of aspirin for adults is 4 g."
    return " ".join([good] * n_good + ["Zebras enjoy classical violin concerts."] * n_bad)


@pytest.mark.parametrize("risk,rule,released", [("medium", "never", True), ("high", "never", True),
                                                ("medium", "high_risk", True), ("high", "high_risk", False),
                                                ("medium", "always", False)])
def test_unsupported_claim_rule(risk, rule, released):
    p = make({"m1": mixed(1, 2)}, approvers=lambda k, i: PolicyApprover(i, block_unsupported=rule), risk=risk)
    assert (ask(p).status is Status.RELEASED) is released


# ------------------------------------------------------------------------------------------------ rec. 8: score range
def test_reachable_range_and_rescaling():
    assert reachable_max() == pytest.approx(70.0)
    assert reachable_max(measured="F") == pytest.approx(30.0)
    assert rescaled(70.0) == 100.0 and rescaled(0.0) == 0.0
    assert rescaled(30.0, measured="F") == 100.0


def test_verdict_floors_put_a_contradiction_in_critical():
    assert with_floors(0.0, 1, 0) > 60 and with_floors(0.0, 0, 1) > 40 and with_floors(12.0, 0, 0) == 12.0
    bad = {"m1": "The maximum daily dose of aspirin for adults is 40 g. " + mixed(5, 0)}
    d = ask(make(bad, config=AHAFConfig(verdict_floors=True)))
    assert d.risk_level.value == "Critical" and d.status is Status.BLOCKED_REGENERATE


def test_median_high_resists_half_the_evaluators_being_faulty():
    def ev(k):
        return (f"f{k}", (lambda c, q, a: 0.0) if k < 2 else (lambda c, q, a: 1.0))
    ans = {f"m{k}": "x y" for k in range(4)}

    def score(how):
        return ask(make(ans, [ev(k) for k in range(4)], config=AHAFConfig(score_aggregate=how))).aggregated_hrs
    assert score("median") == 15.0 and score("median_high") == 30.0


# ------------------------------------------------------------------------------------------------ rec. 9: meaning
@pytest.mark.parametrize("a,b,q,same", [
    ("The dose is 4 g.", "4 g", "What is the dose?", True),
    ("It was founded in 1998 by Larry Page.", "Larry Page founded it in 1998.", "Who founded Google and when?", True),
    ("January 2, 2022", "2 Jan 2022", "When?", True),
    ("It opened in 1998.", "It opened in 1999.", "When did it open?", False),
    ("Paris", "London", "What is the capital?", False),
    ("Three goals", "3", "How many goals?", True),
    ("Jane Doe is the CEO.", "The CEO is John Smith.", "Who is the CEO?", False)])
def test_same_meaning(a, b, q, same):
    assert SameMeaning()(a, b, q) is same and SameMeaning()(b, a, q) is same


def test_entailment_is_asked_only_when_words_differ():
    calls = []

    def ent(p, h):
        calls.append((p, h))
        return 0.9
    s = SameMeaning(entails=ent)
    assert s("Paris", "Paris", "Where?") and not calls
    assert s("by mouth", "orally", "How is it taken?") and len(calls) == 2


def test_disagree_shares():
    s = disagree_shares({"a": "Paris", "b": "Paris.", "c": "London"}, "Where?", SameMeaning())
    assert s == {"a": 0.5, "b": 0.5, "c": 1.0}


# ------------------------------------------------------------------------------------------------ rec. 5: independence
def test_independent_verifiers_are_enforced():
    def vf(fam):
        return lambda k, i: Verifier(i, checker=TextEvaluator(i, family=fam))
    with pytest.raises(ValueError, match="number"):
        make({"m1": "4 g"}, verifiers=vf("number"), config=AHAFConfig(require_independent_verifiers=True))
    make({"m1": "4 g"}, verifiers=vf("overlap"), config=AHAFConfig(require_independent_verifiers=True))


def test_default_verifier_no_longer_revokes_free_text():
    assert ask(make({"m1": "The maximum daily dose of aspirin for adults is 4 g."})).status is Status.RELEASED


def test_evidence_approvers_can_split_a_quorum():
    views = ["score", "refusals", "agreement"]
    cfg = AHAFConfig(abstention_detector=AbstentionDetector(), abstention_rule="all", same_meaning=SameMeaning())
    good = "The maximum daily dose of aspirin for adults is 4 g."
    p = make({"a": good, "b": good, "c": REFUSE}, config=cfg,
             approvers=lambda k, i: EvidenceApprover(i, views[k], max_hrs=40.0))
    ask(p)
    votes = {b.payload["approver_id"]: b.payload["approve"] for b in p.ledger.records("R1", "VOTE")}
    assert votes == {"a0": True, "a1": False, "a2": True}


# ------------------------------------------------------------------------------------------------ rec. 6: ledger
def rehash(led, start):
    for i in range(start, len(led.blocks)):
        b = led.blocks[i]
        b.index, b.prev_hash = i, (led.blocks[i - 1].hash if i else "0" * 64)
        b.hash = sha256(canonical(b.header()))


GOOD = {"m1": "The maximum daily dose of aspirin for adults is 4 g."}


def test_signed_ledger_holds_a_normal_run_and_signs_every_block():
    p = make(GOOD, sign=True, anchor=True)
    assert ask(p).status is Status.RELEASED and p.ledger.verify_chain()[0] and p.anchor.verify(p.ledger)[0]
    assert all(b.signer and b.signature for b in p.ledger.blocks)


@pytest.mark.parametrize("sign,caught", [(False, False), (True, True)])
def test_rewritten_decision_with_recomputed_hashes(sign, caught):
    p = make({"m1": "The maximum daily dose of aspirin for adults is 40 g."}, sign=sign)
    assert ask(p).status is Status.REJECTED
    i = next(b.index for b in p.ledger.blocks if b.record_type == "DECISION")
    p.ledger.blocks[i].payload["status"] = "RELEASED"
    rehash(p.ledger, i)
    assert p.ledger.verify_chain()[0] is not caught


def test_replayed_vote():
    p = make(GOOD, sign=True)
    ask(p, "R1")
    v = p.ledger.records("R1", "VOTE")[0]
    with pytest.raises(LedgerError):                          # the original signature does not fit a new header
        p.ledger.append("VOTE", "R2", v.author, v.payload, v.signature)
    import copy
    b = copy.deepcopy(v)
    b.request_id = "R2"
    p.ledger.blocks.append(b)
    rehash(p.ledger, len(p.ledger.blocks) - 1)
    assert not p.ledger.verify_chain()[0]


def test_truncation_is_caught_by_the_anchor_only():
    p = make(GOOD, sign=True, anchor=True)
    ask(p, "R1")
    ask(p, "R2")
    p.ledger.blocks = [b for b in p.ledger.blocks if b.request_id == "R1"]
    assert p.ledger.verify_chain()[0]
    ok, problems = p.anchor.verify(p.ledger)
    assert not ok and "published" in problems[0]


def test_signed_ledger_refuses_bad_signers():
    reg = Registry()
    a, b, x = Identity("a", "evaluator"), Identity("b", "evaluator"), Identity("x", "evaluator")
    reg.register(a)
    reg.register(b)
    led = Ledger(reg, sign_headers=True)
    with pytest.raises(LedgerError):
        led.append("VOTE", "R", "a", {}, signer=x)           # unregistered
    with pytest.raises(LedgerError):
        led.append("VOTE", "R", "a", {}, signer=b)           # another agent's vote
    with pytest.raises(LedgerError):
        led.append("DECISION", "R", "aggregator", {})        # unsigned
    with pytest.raises(ValueError, match="aggregator"):
        p = make(GOOD)
        AHAFPipeline(p.grounding, p.generators, p.evaluators, p.approvers, p.verifiers, led, config=p.config)


def test_ledger_survives_on_disk_and_a_changed_file_is_refused(tmp_path):
    f = tmp_path / "ledger.jsonl"
    p = make(GOOD, sign=True, path=f)
    ask(p)
    led = Ledger.load(f, p.ledger.registry, sign_headers=True)
    assert led.head == p.ledger.head and len(led.blocks) == len(p.ledger.blocks)
    with pytest.raises(LedgerError, match="already holds"):
        Ledger(p.ledger.registry, path=f)
    f.write_text(f.read_text().replace('"RELEASED"', '"REJECTED"', 1))
    with pytest.raises(LedgerError, match="does not verify"):
        Ledger.load(f, p.ledger.registry, sign_headers=True)


def test_process_identity_signs_without_exposing_the_key():
    i = ProcessIdentity("p", "approver")
    try:
        reg = Registry()
        reg.register(i)
        assert reg.verify("p", {"a": 1}, i.sign({"a": 1})) and not reg.verify("p", {"a": 2}, i.sign({"a": 1}))
        assert not any("rivate" in type(v).__name__ for v in vars(i).values())
    finally:
        i.close()


# ------------------------------------------------------------------------------------------------ rec. 7: risk
def test_risk_classifier_only_raises_the_class():
    class Fake:
        threshold = 0.5

        def probability(self, t):
            return 0.9 if "warfarin" in t else 0.1
    v = ClassifierContextValidator(model=Fake())

    def cls(q, declared="medium"):
        return v.classify_risk(Request("r", q, "help desk", "qa", declared))
    assert cls("What dose of warfarin should my father take?") == "high"
    assert ContextValidator().classify_risk(Request("r", "What dose of warfarin should my father take?", "", "")) == "medium"
    assert cls("Who won the cup?") == "medium" and cls("Who won the cup?", "high") == "high"
    assert cls("Summarise this contract.") == "high"             # the keyword list still counts


# ------------------------------------------------------------------------------------------------ structured sources
REC = json.dumps({"name": "Apna Kitchen", "hours": {"Tuesday": "16:30-21:0"}, "attributes": {
    "OutdoorSeating": True, "WiFi": "no", "BusinessParking": None, "RestaurantsReservations": False}, "business_stars": 4.5})


@pytest.mark.parametrize("text,verdict", [
    ("Apna Kitchen has outdoor seating.", "SUPPORT"), ("Apna Kitchen has no outdoor seating.", "CONTRADICT"),
    ("Apna Kitchen offers free wifi.", "CONTRADICT"), ("Apna Kitchen is open Tuesday from 4:30 PM to 9 PM.", "SUPPORT"),
    ("Apna Kitchen is open Tuesday until 10 PM.", "CONTRADICT"), ("Apna Kitchen has business parking.", "NO_COVERAGE"),
    ("Apna Kitchen has 4.5 stars.", "SUPPORT"), ("Apna Kitchen takes reservations.", "CONTRADICT")])
def test_structured_evaluator(text, verdict):
    ctx = GroundedContext("r", "medium", [Document("S", "s", True, (), REC)])
    ev = StructuredEvaluator(Identity("e", "evaluator"))
    assert ev.check_claim(Claim("answer", "s", text), ctx) is Verdict(verdict)


# ------------------------------------------------------------------------------------------------ refusal flag, report
def test_flagged_refusal():
    assert parse_flagged_answer('{"answerable": false, "answer": ""}') == ("", True)
    assert parse_flagged_answer('```json\n{"answerable": true, "answer": "4 g"}\n```') == ("4 g", False)
    assert parse_flagged_answer("4 g") == ("4 g", None)


def test_a_generator_can_declare_its_own_refusal():
    p = make({"m1": "x"}, config=AHAFConfig(abstention_detector=AbstentionDetector()))
    p.generators[0] = CallableGenerator("m1", lambda r, c: Response("", "Unknown", [], abstained=True))
    assert ask(p).status is Status.RELEASED_ABSTENTION


def test_outcome_table_and_coverage():
    rows = [{"answerable": True, "outcome": o} for o in ("correct", "correct", "false refusal", "hallucinated")] + \
           [{"answerable": False, "outcome": o} for o in ("honest refusal", "nothing", "hallucinated", "honest refusal")]
    t = outcome_table(rows)
    assert (t["hallucinated_per_100"], t["correct_per_100_answerable"], t["safe_per_100_unanswerable"]) == (25.0, 50.0, 75.0)
    assert t["coverage_per_100"] == 50.0 and t["hallucinated_share_of_released"] == 50.0
    assert risk_coverage([1, 2, 3, 4], [0, 0, 1, 1])["aurc"] == pytest.approx((0 + 0 + 1 / 3 + 1 / 2) / 4)
    assert at_coverage([1, 2, 3, 4], [0, 0, 1, 1], 0.5) == 0.0
    assert paired_bootstrap([1] * 50, [0] * 50)["ci95"] == [-100.0, -100.0]


def test_response_level_family_still_works_beside_question_family():
    sig = [("weak", lambda c, q, a: 0.1)]
    p = make({"m1": "4 g"}, sig, lax, passing)
    i = Identity("e2", "evaluator")
    p.ledger.registry.register(i)
    p.evaluators = [ResponseLevelEvaluator(i, family="rl", scorer=lambda c, a: 0.2)]
    assert ask(p).status is Status.RELEASED
