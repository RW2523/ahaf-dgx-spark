# Stage 5 fix: build and re-test

13 December 2026, NVIDIA DGX Spark. Follows the AHAF evaluation report
(https://claude.ai/artifact/K5sBPYoxa4hNAAMzvn7jZT), recommendation 1.

With the fix, AHAF delivered 8.5 hallucinated answers per 100 questions on a held-out set of 400 questions.
As shipped it delivered 31.8, and the best of the four models with no gate delivered 19.0.

## What was built

The fix is in a patched copy of the package, `../ahaf_v2/ahaf_multiagent`. The original in `../ahaf_src` is
untouched. `stage5_fix.patch` is the difference, and `../ahaf_v2/ahaf_multiagent/STAGE5_FIX.md` describes it.

- **Refusal as an outcome.** A refusal is recognised at stage 4, recorded in the ledger and never scored. When
  enough models refuse (one, by default), the pipeline returns `RELEASED_ABSTENTION` and releases a fixed
  refusal sentence, not a model's own wording.
- **Question-aware check.** The request now reaches evaluators and verifiers. A response-level detector can
  check the question and the answer as one statement instead of the answer alone.
- **Verifier repair.** A verifier reads a contradiction from the verdicts, so a detector can serve as its checker.

Both changes are opt-in.

## Checks that nothing else moved

| Check | Result |
| --- | --- |
| Package tests | 100 pass: the original 70 unchanged, 30 new |
| Options off, 240 live requests, lexical evaluators | Every decision identical to the original package |
| Options off, 240 live requests, MiniCheck evaluators | Every decision identical |
| Options off, RAGTruth (lexical, lexical + MiniCheck, MiniCheck only) | Results identical in all three |

## Re-test

Two question sets, each request through the real pipeline and ledger with four local models.
The fix was designed on the first set. The second set uses 200 passages the first never touched.

| Four models | Design set, 240 questions | Held-out set, 400 questions |
| --- | --- | --- |
| Best model, no gate (llama3.1) | 19.2 hallucinated per 100 | 19.0 |
| Worst model, no gate (llama3.2) | 28.8 | 29.0 |
| AHAF as shipped | 30.4 (73) | 31.8 (127) |
| AHAF with the fix | 11.3 (27) | 8.5 (34) |
| Fix minus shipped, 95% interval | -19.2 (-24.2 to -14.6) | -23.2 (-27.5 to -19.2) |
| Fix minus best ungated model, 95% interval | -7.9 (-11.7 to -4.6) | -10.5 (-13.8 to -7.5) |

Held-out set in full (200 answerable and 200 unanswerable questions):

| Configuration | Hallucinated per 100 questions | Correct per 100 answerable | Honest refusals per 100 unanswerable | Refusals per 100 answerable | Nothing delivered per 100 |
| --- | --- | --- | --- | --- | --- |
| Best model, no gate (llama3.1) | 19.0 | 97.0 | 63.0 | 2.0 | 0 |
| AHAF as shipped, lexical evaluators | 31.8 | 95.5 | 2.5 | 0.5 | 19.0 |
| AHAF as shipped, MiniCheck on the answer alone | 24.8 | 88.5 | 2.0 | 0.0 | 30.0 |
| Refusal outcome only, lexical evaluators | 11.3 | 90.5 | 79.0 | 7.0 | 0.5 |
| Question-aware check only | 17.0 | 94.5 | 3.0 | 0.5 | 34.0 |
| **Fix: refusal outcome + question-aware check** | **8.5** | **91.0** | **79.0** | **7.0** | **3.0** |
| Fix, refusal released when 2 of 4 refuse | 12.5 | 94.0 | 61.0 | 1.5 | 9.3 |
| Fix, refusal released when 3 of 4 refuse | 15.0 | 94.5 | 50.5 | 0.5 | 12.3 |

- **Most of the gain is the refusal outcome.** On its own it took the shipped gate from 31.8 to 11.3.
  The question-aware check took it from 11.3 to 8.5.
- **The question-aware check matters more with one model.** A single model with the fix delivered 9.8 to 12.5
  hallucinations per 100; with the refusal outcome alone, 16.8 to 23.0.
- **Detection improved on answers that are not refusals** (1,141 answers, 32.8% hallucinated). AUROC: lexical
  0.502, MiniCheck on the answer alone 0.635, question-aware 0.838.
- **The ledger held.** 9,024 blocks for the 400 requests, chain valid, 1.1 seconds of pipeline time.

## What it costs and where it still fails

- **Refusals to answerable questions rose from 0.5 to 7.0 per 100.** In 13 of the 14 cases one model refused
  while another had the correct answer. Correct answers delivered fell from 95.5 to 91.0 per 100 answerable.
  Requiring two refusals cuts this to 1.5 and raises hallucinations to 12.5.
- **When every model invents, the gate still mostly passes it.** 33 of the 34 remaining hallucinations are on
  unanswerable questions where no model refused. There were 42 such questions and the question-aware check
  blocked 9.
- **The refusal detector is a phrase list.** On the held-out set it read 3 real answers as refusals
  ("... were not addressed in the treaty").

## RAGTruth with the refusal rule on

RAGTruth has six models of unequal quality and mostly answerable questions. The rule "one refusal is enough"
is too eager there.

| Refusal rule | Answers released (of 450 sources) | Hallucinated among them | Refusals released |
| --- | --- | --- | --- |
| Off (original) | 261 | 6 | 0 |
| One of six | 242 | 5 | 26 |
| Majority (four of six) | 260 | 6 | 1 |

In 24 of the 26 refusals under rule "one", GPT-4 had given an answer the annotators labelled faithful.
RAGTruth does not record whether the passages held the answer, so these refusals cannot be scored as right or
wrong. Set the rule to the mix of models: "one" for models of similar quality, a majority when a weak model
sits beside a strong one.

## Limits

- Both question sets come from SQuAD 2.0, with 3B to 8B models and a refusal instruction in the prompt.
- An answer to an unanswerable question counts as hallucinated by construction.
- Answers the automatic grader marked wrong on answerable questions were checked by hand: 52 on the held-out
  set, of which 42 were supported by the passage and 10 were real errors.
- One detector (MiniCheck Flan-T5-Large) was tested, at its default threshold of 0.5.

Results: `out/fix_results.json` and `out/ragtruth_refusal.json`. Commands: `README.md`.

## New-data test (RGB benchmark, added later)

The limit above ("both question sets come from SQuAD 2.0") was tested with a third set from a different source:
598 requests built from 299 questions of the RGB news benchmark (https://github.com/chen700564/RGB), each question
used once with its answer passage among two distractors and once with three distractors only. Same four models,
same fix configuration. Full report: https://claude.ai/artifact/LZERh6N8iiQh331mLo2HXo

Per 100 requests (hallucinated, nothing) or per 100 answerable requests (correct, wrong refusals):

| Gate | Hallucinated | Correct | Honest refusals per 100 unanswerable | Wrong refusals | Nothing delivered |
| --- | --- | --- | --- | --- | --- |
| Best model alone (llama3.1), no gate | 9.0 | 92.0 | 82.6 | 7.4 | 0 |
| AHAF as shipped | 14.9 | 94.6 | 8.0 | 0.3 | 33.6 |
| Refusal outcome only | 4.5 | 81.9 | 92.3 | 15.4 | 0.7 |
| Fix, one refusal (default) | 3.3 | 82.6 | 92.3 | 15.4 | 1.5 |
| Fix, two refusals | 5.7 | 91.6 | 86.3 | 5.4 | 2.7 |
| Fix, three refusals | 9.4 | 94.6 | 76.3 | 2.3 | 4.0 |

- Fix minus shipped: -11.5 hallucinated per 100 (95% interval -14.2 to -9.0). Fix minus best model alone: -5.7
  (-7.7 to -3.8). Two-refusal rule minus shipped: -9.2 (-11.5 to -7.0); minus best model alone: -3.3 (-5.4 to -1.3).
- Cost: the default rule refused 46 of 299 answerable requests; in 42 of them another model had the correct answer.
- Remaining failure: all 20 hallucinated answers came from requests where no model refused. Of 23 unanswerable
  requests that all four models answered, the fix blocked 4 (shipped: 2).
- Refusal detector: 1,008 of 2,392 answers read as refusals (875 the fixed sentence, 133 other wording); 3 answers
  that held the correct fact inside a refusal phrase were read as refusals.
- Hand check: 49 answers graded wrong on answerable requests; 31 supported by the passage, 18 real errors. 13 of the
  31 are true statements that do not give the asked fact; counting them as hallucinated gives 15.9 (shipped) and
  4.3 (fix) per 100.
- Fully live run of 40 requests (`e2e_live.py 40`): 768 ledger blocks, chain valid, 38 of 40 decisions equal to the
  stored-answer run; 5 of 160 answers differed between the two runs at temperature 0 with a fixed seed.

## Risk-based refusal rule (added after the new-data test)

Built into the patched package: `abstention_rule` accepts a mapping from the stage 2 risk class to a rule, and
`ahaf.RISK_BASED_RULE` is `{"high": "one", "default": 2}`. 8 new unit tests; 108 pass, the original 70 pass, and
`stage5_fix.patch` applied to the original package gives the same 108.

- Every request classed high risk: the same decision as the plain rule "one" on all 1,238 requests of the three sets.
- No request classed high risk: the same decision as the plain rule 2 on all 1,238.
- A fixed half declared high risk, and the class set by the package's stage 2: every decision equals the plain rule
  its risk class selects.
- The earlier eight configurations give the same figures as before on all three sets.

Half of the requests declared high risk, per 100 requests (hallucinated) or per 100 answerable (correct, wrong refusals):

| Question set | Hallucinated, shipped | Hallucinated, risk-based rule | Correct | Wrong refusals | Difference from shipped (95% interval) |
| --- | --- | --- | --- | --- | --- |
| Design (240) | 30.4 | 14.2 | 95.0 | 2.5 | -16.2 (-21.2 to -11.7) |
| Held-out (400) | 31.8 | 10.8 | 93.0 | 4.5 | -21.0 (-25.2 to -16.8) |
| New, RGB (598) | 14.9 | 4.8 | 87.0 | 10.7 | -10.0 (-12.5 to -7.7) |

- Live run (`e2e_live_risk.py 20`): 20 requests, each declared high and medium risk, 80 live model calls, 40
  decisions. All 40 followed the rule and recorded the risk class, the rule entry and the required number in the
  ledger; 860 blocks, chain valid; 39 of 40 decisions equal to the stored-answer run. One request changed with its
  risk class: declared high it was refused, declared medium the correct answer was released.
- Limit: the package's stage 2 classed 2 of the 1,238 test questions as high risk (ten-word list), so the rule
  depends on the requester declaring the risk until that list is replaced.
- Limit: the value 2 was chosen after the two-refusal results on these sets were known; no new data validates it.
