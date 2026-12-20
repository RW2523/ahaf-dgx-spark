# AHAF v3: results

All settings were fixed in `out/v3_frozen.json` (2026-12-14 01:39, with code hashes) before any result on the final test set
was computed. Package: `../ahaf_v2/ahaf_multiagent` (`V3.md`); difference from the original: `ahaf_v3.patch`.

## Final test: RepLiQA, 600 requests, half unanswerable, invented documents

| Configuration | Hallucinated per 100 | Correct per 100 answerable | Hallucinated among released |
|---|---|---|---|
| Best small model, no gate (qwen2.5 7B) | 30.0 | 99.0 | 37.7% |
| 32B model, no gate | 30.5 | 99.0 | 38.1% |
| AHAF original | 35.3 | 98.3 | 41.8% |
| Stage 5 fix, one refusal | 23.8 | 97.3 | 32.9% |
| **AHAF v3** | **12.7** | **97.7** | **20.6%** |
| AHAF v3, high-risk limit | 2.2 | 82.0 | 5.0% |
| AHAF v3, one model (llama3.1 8B) | 10.5 | 95.0 | 18.1% |
| AHAF v3, one model (32B) | 10.2 | 94.3 | 17.7% |

v3 minus original: -22.7 hallucinated per 100 (95% interval -26.2 to -19.5), -0.3 correct per 100 requests (-1.3 to 0.7).
The ledger (16,477 blocks) and anchor verified.

## What did not work

- **The release limit did not transfer.** Target 10% hallucinated among released, measured 20.6%. All four models answered 50% of the
  unanswerable requests here, against 8 to 26% on the development sets. After the test, recalibrating on 100 labelled requests from
  the new domain gave 9.2% on average (10th to 90th percentile 2.6 to 15.4%). That analysis is exploratory.
- **Four models are not better than one** at equal numbers of released answers (30 against 29 hallucinated among 300).
- **The independent verifier** vetoed one release, a correct one.
- **Fitted detector weights** transferred worse than equal weights; the unfitted median was close to both.
- **A word-frequency risk classifier** was rejected (28% false alarms). The LLM judge with the keyword list finds 79% of medical,
  47% of legal and 34% of accounting questions at 3.5% false alarms.
- **The generators' own refusal flag** is built and unit-tested but not measured.

## Commands (run in this folder)

| Step | Command | Output |
|---|---|---|
| Final test set | `venv/bin/python repliqa_prep.py`, then `python3 live_gen.py --items out/live_items_repliqa.json --tag _repliqa` | `out/live_answers_repliqa.jsonl` |
| Signals | `venv/bin/python signals.py reader <sets>`, `python3 signals.py judge <model> <sets>` | `out/sig_*.json` |
| 32B baseline | `python3 gen_big.py`, `python3 big_signals.py` | `out/big_answers_repliqa.jsonl` |
| Cross-validation, limits | `venv/bin/python v3_eval.py dev` | `out/v3_dev.json` |
| Freeze, then test once | `venv/bin/python v3_eval.py freeze`, `... test` | `out/v3_frozen.json`, `out/v3_test.json` |
| Grading | `python3 grade_repliqa.py`, `python3 repliqa_review.py` | `out/live_manual_review_repliqa.json` |
| After the test | `venv/bin/python v3_posthoc.py`, `v3_selfjudge.py` | `out/v3_posthoc.json` |
| RAGTruth, equal coverage | `python3 v3_ragtruth.py`, `python3 structured_eval.py test` | `out/v3_ragtruth.json` |
| Failed probes re-run, ledger attacks | `python3 v3_probes.py` | `out/v3_probes.json` |
| Risk classification | `venv/bin/python risk_compare.py`, `risk_union.py` | `out/risk_union.json` |
| Fully live run (30 requests, 15 min) | `venv/bin/python e2e_v3.py 30` | `out/e2e_v3/` |

Live run: 27 of 30 decisions equal the stored-answer run, 799 blocks reloaded from disk and verified, 8 of 8 live probes hold,
median 29 s per request on the shared GPU. Four live answers were graded by hand because their wording was new.
