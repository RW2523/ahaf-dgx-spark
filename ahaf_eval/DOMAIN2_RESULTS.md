# The three open points of the domain test, closed

Run on the DGX Spark on 2026-12-20, after `DOMAIN_RESULTS.md`. That test left three things that did not go as planned:
the financial set's labels were flawed, its recount was made after the results were seen, and the stage 2 risk
classifier was not in the tested pipeline. This run deals with each. The protocol (`out/domain2/protocol.json`) was
written at 19:17, before the label check and before any model answered a question of the new set. No setting was
changed: versions 3 and 4 are the ones frozen on 2026-12-14 and 2026-12-19.

## 1. A financial set whose "unanswerable" labels hold

**The fault in the first set.** A question was made unanswerable by removing the paragraph that held its answer.
Financial reports repeat themselves, so the answer often stayed in the table or in another paragraph.

**The rebuilt set (`finance2`, `finance2_prep.py`).** Each unanswerable question asks for one figure from a table, and
that table row is removed. For a figure, any answer other than the true value is wrong, so a label can only be off when
the value can still be read or worked out.

| Step | Rule, fixed before any model answered | Left |
|---|---|---|
| Candidates from 2,181 unused reports | The answer is a figure of three digits or more, found in exactly one table row | 195 pairs |
| Automatic rejections (already applied above) | Row is a total, a margin or a ratio; the figure appears elsewhere; a sentence names the row and gives a figure | |
| Label check by hand, all 195 read | The figure can be read off what is left; another row answers the question; the figure is a sum or difference of at most three figures left; the question is garbled | 132 pairs |
| Worked-out rule | A model's answer to the unanswerable question states the removed figure | 131 pairs |

The final set has 262 requests: 131 answerable and 131 unanswerable, each pair on the same report. One reviewer (the AI
assistant) made the label check; `out/domain2/label_check.json` lists every rejection with its reason.

## 2. The financial result, by protocol

Graded as before: by rule, then by the grading model, and the 31 uncertain answers by hand before any gate was run
(14 wrong, 17 acceptable; `out/domain2/hand_check_notes.md`). The frozen test ran once (19:44, exit 0; every ledger
and anchor verified).

| System | Hallucinated per 100 requests | Correct per 100 answerable | Hallucinated share of released answers |
|---|---|---|---|
| Best single model, no gate (llama3.1 8B) | 4.2 | 96.9 | 8.0% |
| AHAF original | 17.2 | 90.1 | 27.6% |
| First fix | 1.5 | 87.0 | 3.4% |
| AHAF v3 | 0.8 | 84.0 | 1.8% |
| **AHAF v4** | **0.0** | **79.4** | **0.0%** |
| **AHAF v4-fast** | **0.0** | **93.1** | **0.0%** |
| AHAF v4, one model (llama3.1 8B) | 0.0 | 75.6 | 0.0% |
| AHAF v4-fast, one model | 0.0 | 90.1 | 0.0% |

- **The 10% target is met with no setting changed.** Version 4 released 104 answers and version 4-fast 122, none
  hallucinated. With that many, the true rate could still be up to about 3%.
- **Version 4-fast is the better of the two here.** It released 6.9 more correct answers per 100 requests than
  version 4 (95% interval 4.2 to 9.9) with the same hallucination count.
- **The original gate is again worse than no gate:** 17.2 hallucinated per 100 against 4.2 for the best single model.
- **This set is easier than the others.** A missing table row is easy to notice: the models refused 91 to 122 of the 131
  unanswerable questions on their own, and all four answered only 6 of them. On RepLiQA all four answered 154 of 300.
  So this result says the limits do not break on financial tables. It does not test the hardest case.
- **Detectors (AUROC):** Nemotron 0.986, version 3's fused check 0.974, qwen3 judge 0.941, qwen2.5 judge 0.932.
- **Not a measure of progress.** The first financial set gave 7.4% for version 4. The two sets hold different
  questions, so the gap between 7.4% and 0.0% says nothing about the system. The recount made after the first test
  (0.7%) stays a side note.

## 3. Stage 2 in the loop

Each request is classified by stage 2: high-risk when the llama3.1 classifier gives 0.5 or more, or the keyword list
matches. A flagged request gets the frozen high-risk limits; the others get the standard limits. The harness builds one
pipeline per risk class, so each request is counted from the pipeline of its own class (`domain2_eval.py stage2`). For
the three earlier sets the two runs are the stored ones from the domain test.

| Set (flagged high-risk) | System | Standard limits for all | Stage 2 decides per request |
|---|---|---|---|
| Legal (158 of 300) | v3 | 1.0 / 57.3 / 3.4% | 0.0 / 34.7 / 0.0% |
| | v4 | 0.0 / 46.0 / 0.0% | 0.0 / 29.3 / 0.0% |
| | v4-fast | 0.0 / 48.7 / 0.0% | 0.0 / 46.0 / 0.0% |
| Medical (291 of 300) | v3 | 15.3 / 69.3 / 30.7% | 0.7 / 6.7 / 16.7% |
| | v4 | 1.0 / 61.3 / 3.2% | 0.3 / 6.7 / 9.1% |
| | v4-fast | 1.0 / 71.3 / 2.7% | 1.0 / 67.3 / 2.9% |
| Financial, first build (14 of 300) | v3 | 8.0 / 87.3 / 15.5% | 7.3 / 85.3 / 14.7% |
| | v4 | 3.3 / 84.0 / 7.4% | 3.0 / 82.7 / 6.8% |
| | v4-fast | 5.0 / 92.7 / 9.7% | 5.0 / 92.7 / 9.7% |
| Financial, rebuilt (26 of 262) | v3 | 0.8 / 84.0 / 1.8% | 0.8 / 75.6 / 2.0% |
| | v4 | 0.0 / 79.4 / 0.0% | 0.0 / 72.5 / 0.0% |
| | v4-fast | 0.0 / 93.1 / 0.0% | 0.0 / 92.4 / 0.0% |

Each cell: hallucinated per 100 requests / correct per 100 answerable / hallucinated share of released answers.

- **The classifier works, and the high-risk limits do not.** On medical text it flags 291 of 300 questions, which is
  right for medical questions. Versions 3 and 4 then release 6.7 correct answers per 100 answerable, down from 69.3 and
  61.3 (version 4: 27.3 fewer per 100 requests, 95% interval 22.3 to 32.3).
- **The fault is version 3's high-risk limit**, which version 4 inherits: with it alone, version 3 releases 5.3 correct
  answers per 100 on medical text.
- **Version 4-fast barely moves:** 71.3 to 67.3 on medical text, 48.7 to 46.0 on contracts, with no more hallucinated
  answers. Its high-risk limit is the only usable one.
- **Shares on medical text with stage 2 in the loop rest on very few answers.** Version 4 released 11 answers there,
  one of them hallucinated (9.1%).
- **The keyword list and the classifier disagree by domain.** Contracts: keyword list 158, classifier 32. Medical:
  keyword list 31, classifier 290. Financial: 9 and 5 on the first set, 21 and 7 on the rebuilt one.

## What this changes

1. The headline of the domain test stands, now with a financial result that follows the protocol: with settings
   unchanged, versions 4 and 4-fast stay under the 10% target on contracts, medical abstracts and financial reports.
2. Version 4-fast should be the default. It matches version 4 on hallucinated answers on every domain set, releases
   more correct answers on each, and is the only version that survives stage 2 being switched on.
3. The high-risk limits of versions 3 and 4 need to be replaced before stage 2 is used in practice.

## Limits

- One reviewer made the label check and the hand check. No second person has reviewed either.
- The rebuilt financial set tests table lookups only, and its unanswerable questions are easy to spot.
- 131 pairs is fewer than the 150 planned; all unused reports were exhausted.
- The stage 2 result uses the frozen high-risk limits as they are. No other limit was tried.

## Files and commands

| Step | Command | Output |
|---|---|---|
| Candidates, pool, final set | `python3 -I finance2_prep.py candidates`, `pool`, `final` | `out/domain2/finance2_candidates.json`, `label_check.json`, `out/live_items_finance2.json` |
| Answers | `python3 live_gen.py --items out/live_items_finance2_pool.json --tag _finance2` | `out/live_answers_finance2.jsonl` |
| Detectors | `signals.py reader`, `signals.py judge <model>`, `score_minicheck.py`, `nem_judge.py` (set `finance2`) | `out/sig_*_finance2.json` |
| Grading and hand check | `python3 grade_set.py finance2`, `review_set.py list` and `write` | `out/live_manual_review_finance2.json` |
| Risk class of every question | `python3 domain2_eval.py flags legal medical finance finance2` | `out/domain2/risk_flags_<set>.json` |
| Frozen test, once | `venv/bin/python domain2_eval.py test` | `out/domain/test_finance2.json`, `out/domain2/test_finance2.txt` |
| Stage 2 in the loop | `venv/bin/python domain2_eval.py stage2 legal medical finance finance2` | `out/domain2/stage2_<set>.json` |
| Dashboard data | `python3 dashboard_data.py` | `out/dashboard/*.json` |
