# Stage 5 fix: refusal as an outcome, and question-aware evaluation

This copy of the package adds two opt-in changes to the original `ahaf_multiagent` code. With the options off,
every decision is identical to the original package (checked on the 240 live requests of the evaluation and on
the RAGTruth experiment).

## Why

In the original flow, stage 5 is called as `evaluate(response, context)`. The evaluator never sees the question,
and a refusal ("I cannot answer this from the context") is scored like any other answer.

- A refusal shares no words with the sources, so it is reported as unsupported and blocked.
- An answer to a question the sources cannot answer is usually built from the sources' own words, so it is
  reported as supported and released.

On a live run with four local models this made the gate deliver more hallucinated answers than the models
did without it.

## What changed

| File | Change |
| --- | --- |
| `ahaf/abstention.py` (new) | `AbstentionDetector` (refusal phrasings, replaceable by any object with `is_abstention(text)`) `required_abstentions(rule, n, risk_class=None)`, and `RISK_BASED_RULE` with `rule_for_risk(rule, risk_class)` for a rule set by risk class |
| `ahaf/pipeline.py` | `AHAFConfig.abstention_detector`, `abstention_rule` (`'one'`, `'majority'`, `'all'`, an integer, or a mapping from the stage 2 risk class to one of those) and `abstention_message`. Refusals are recorded and not scored. When enough generators refuse, the pipeline returns `Status.RELEASED_ABSTENTION` and releases the fixed message. Below the rule, refusing responses are left out of selection and flagged as `abstention|<model>`. The request is passed to evaluators and verifiers. The stage 7 audit expects n x (scored candidates) evaluations |
| `ahaf/agents.py` | `Evaluator.evaluate(resp, ctx, req=None)` and `Verifier.attest(resp, ctx, audit_findings, req=None)`. Agents written without a `req` parameter are called as before. A verifier now reads a contradiction from the CONTRADICT verdicts instead of `F > 0`, so a response-level detector can serve as a verifier's checker |
| `ahaf/detectors.py` | `ResponseLevelEvaluator(question_aware=True, qa_template="{question} {answer}")` hands the scorer the question and the answer as one statement |
| `ahaf/text_eval.py` | `claims_from_text(..., keep_short=True)` keeps a one-word answer as one claim instead of none |
| `ahaf/records.py` | `Status.RELEASED_ABSTENTION`, `Response.abstained`, `Decision.abstentions`, `Decision.released_text` |
| `tests/test_stage5_fix.py` (new) | 38 tests, 8 of them for the risk-based rule; the original 70 are unchanged and pass |

## Use

```python
from ahaf import AbstentionDetector, AHAFConfig
from ahaf.detectors import ResponseLevelEvaluator, minicheck_scorer

score = minicheck_scorer()                      # any scorer(context, statement) -> risk in [0, 1]
evaluators = [ResponseLevelEvaluator(identity, family="minicheck-question-aware", scorer=score,
                                     question_aware=True) for identity in evaluator_identities]
config = AHAFConfig(abstention_detector=AbstentionDetector(), abstention_rule="one",
                    require_distinct_evaluator_families=False)
```

Ask every generator for one fixed refusal sentence when the sources do not hold the answer, and build
free-text claims with `claims_from_text(text, doc_id, keep_short=True)`.

## Refusal rule set by risk

With `abstention_rule="one"` a single refusing model withholds an answer the other models had right. On long
passages that was frequent (46 of 299 answerable requests in the RGB test). The rule can therefore depend on the
risk class that stage 2 gives the request:

```python
from ahaf import RISK_BASED_RULE          # {"high": "one", "default": 2}

config = AHAFConfig(abstention_detector=AbstentionDetector(), abstention_rule=RISK_BASED_RULE,
                    require_distinct_evaluator_families=False)
```

- A request classed `high` is refused when one generator refuses; any other request needs two.
- Any mapping works, for example `{"high": "one", "low": "majority", "default": 2}`. It must have a `"default"`
  entry, and every entry is checked against the number of generators when the pipeline is built.
- With a mapping, the AGGREGATE and DECISION records also hold `risk_class`, `abstention_rule` (the entry that
  applied) and `required_abstentions`. With a plain rule the records are unchanged.
- The risk class is the one stage 2 sets: `high` when the requester declares it or when the request contains one
  of the ten high-risk terms in `ahaf/grounding.py`. In the three test sets that list classed 2 of 1,238
  questions as high risk, so in practice the requester has to declare the risk.

## Limits

- The refusal detector is a phrase list. A refusal worded another way is treated as an answer and scored.
- With `abstention_rule="one"`, one model's wrong refusal withholds an answer the others had right.
- A refusal is released without approver votes or verifier attestations: it asserts nothing about the sources.
  The DECISION and FINAL records name the refusing models and the rule.
- The question-aware check needs a response-level detector. The lexical evaluators cannot use the question.
