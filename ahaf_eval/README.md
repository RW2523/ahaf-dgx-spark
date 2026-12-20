# AHAF evaluation on the DGX Spark

Scripts, inputs and outputs behind the evaluation report
(https://claude.ai/artifact/K5sBPYoxa4hNAAMzvn7jZT). The `ahaf` package under
`../ahaf_src/ahaf_multiagent` is used unmodified.

| Step | Command (run in this folder) | Output |
| --- | --- | --- |
| Architecture probes (12 scenarios) | `python3 probes.py` | `out/probes.json` |
| RAGTruth, lexical evaluators (authors' script) | `python3 ../ahaf_src/ahaf_multiagent/experiments/ragtruth/run_ragtruth.py --data data/RAGTruth/dataset --out out/ragtruth_lexical` | `out/ragtruth_lexical/results.json` |
| RAGTruth decision analysis | `python3 ragtruth_analysis.py` | `out/ragtruth_analysis.json` |
| MiniCheck scores for RAGTruth (GPU) | `venv/bin/python score_minicheck.py ragtruth --train-sample 1200` | `out/minicheck_cache.json` |
| RAGTruth with MiniCheck inside AHAF | `python3 ragtruth_minicheck.py` | `out/ragtruth_minicheck_summary.json` |
| Live answers from four Ollama models | `python3 live_gen.py 120` | `out/live_answers.jsonl` |
| Manual review file for graded answers | `python3 live_eval.py review` | `out/live_manual_review.json` |
| MiniCheck scores for the live answers | `python3 live_eval.py pairs` then `venv/bin/python score_minicheck.py pairs out/live_pairs.jsonl out/minicheck_live.json` | `out/minicheck_live.json` |
| Live answers through AHAF | `python3 live_eval.py run` | `out/live_results.json` |
| Prototype of the recommended changes | `python3 live_improve.py` | `out/live_improve.json` |

## Stage 5 fix and its re-test

The fix (refusal as an outcome, question-aware check) is built into a patched copy of the package at
`../ahaf_v2/ahaf_multiagent`; `stage5_fix.patch` is the difference from the original and
`../ahaf_v2/ahaf_multiagent/STAGE5_FIX.md` describes it. The original package is untouched.

| Step | Command (run in this folder) | Output |
| --- | --- | --- |
| Unit tests of the patched package (108) | `python3 -m pytest -q ../ahaf_v2/ahaf_multiagent` | |
| Held-out answers from the four models (400 questions on unused passages) | `python3 live_gen.py 200 --seed 11 --tag _heldout --exclude out/live_items.json` | `out/live_answers_heldout.jsonl` |
| MiniCheck scores for the held-out answers (answer alone and question + answer) | `python3 fix_eval.py pairs heldout` then `venv/bin/python score_minicheck.py pairs out/live_pairs_all_heldout.jsonl out/minicheck_live_all_heldout.json` | `out/minicheck_live_all_heldout.json` |
| Answers to check by hand | `python3 fix_eval.py review heldout` | `out/live_review_candidates_heldout.json` |
| Original and fixed pipeline on both question sets | `python3 fix_eval.py run` | `out/fix_results.json` |
| RAGTruth regression, options off | `AHAF_PKG=../ahaf_v2/ahaf_multiagent AHAF_OUT_SUFFIX=_v2 python3 ragtruth_minicheck.py` | `out/ragtruth_minicheck_summary_v2.json` |
| RAGTruth with the refusal rule on | `python3 ragtruth_refusal.py` | `out/ragtruth_refusal.json` |

## New-data test of the fix (RGB benchmark)

A third question set from a different source: `data/RGB/en_refine.json` from https://github.com/chen700564/RGB
(news from 2022-2023). Each of 299 questions is used once with the answer passage among two distractors and once
with three distractors only, which gives 598 requests. Results are in the report
https://claude.ai/artifact/LZERh6N8iiQh331mLo2HXo and in `out/fix_results.json` under `rgb`.

| Step | Command (run in this folder) | Output |
| --- | --- | --- |
| Probes on the patched package, fix off | `AHAF_PKG=../ahaf_v2/ahaf_multiagent AHAF_OUT_SUFFIX=_v2 python3 probes.py` | `out/probes_v2.json` |
| Build the question set | `python3 rgb_prep.py` | `out/live_items_rgb.json` |
| Answers from the four models (23 min) | `python3 live_gen.py --items out/live_items_rgb.json --tag _rgb` | `out/live_answers_rgb.jsonl` |
| MiniCheck scores (14 min) | `python3 fix_eval.py pairs rgb` then `venv/bin/python score_minicheck.py pairs out/live_pairs_all_rgb.jsonl out/minicheck_live_all_rgb.json` | `out/minicheck_live_all_rgb.json` |
| Answers to check by hand | `python3 fix_eval.py review rgb` | `out/live_review_candidates_rgb.json` |
| Original and fixed pipeline on all three sets | `python3 fix_eval.py run` | `out/fix_results.json`, `out/fix_per_request.json` |
| What the fix still gets wrong | `python3 fix_breakdown.py rgb` | `out/fix_breakdown_rgb.json` |
| Live probes and a fully live run of 40 requests (11 min) | `venv/bin/python e2e_live.py 40` | `out/e2e_v2/live_e2e.json`, `out/e2e_v2/live_ledger.json` |
| Live run of the risk-based refusal rule: 20 requests, each declared high and medium risk (6 min) | `venv/bin/python e2e_live_risk.py 20` | `out/e2e_v2/live_risk.json`, `out/e2e_v2/live_risk_ledger.json` |

`out/live_manual_review_rgb.json` holds the hand-check verdicts for the 49 answers the automatic grader marked
wrong (31 supported by the passage, 18 real errors); `fix_eval.py run` reads it. `out/e2e_v2/` also holds the demo
and simulation outputs of the patched package.

Notes

- `venv/` is an isolated environment layered on the `omni` conda environment (PyTorch with CUDA); only
  `nltk`, `minicheck` and `accelerate` were installed into it. No other environment was changed.
- `models/` holds the MiniCheck Flan-T5-Large weights (5.9 GB) and can be deleted; it is downloaded again on demand.
- `data/` holds the public RAGTruth repository and the SQuAD 2.0 dev set.
- `live_improve.py` needs `out/minicheck_live_qa.json`: build `out/live_pairs_qa.jsonl` with the two
  question-aware formats used in that script, then score it with `score_minicheck.py pairs`.

## Risk-based refusal rule

`ahaf.RISK_BASED_RULE` (`{"high": "one", "default": 2}`) as `AHAFConfig.abstention_rule` releases a refusal on one
refusing model for a request classed high risk and asks for two on any other. `fix_eval.py run` tests it in four
configurations on all three question sets (every request classed high, none, a fixed half declared high, and the
class set by the package's own stage 2) and checks, request by request, that each decision equals the plain rule
its risk class selects; the result is under `risk_based_rule` in `out/fix_results.json`.

## Version 3 (remaining recommendations) and its final test

`V4_RESULTS.md` has the version 4 results (Nemotron decision model, retrieval stage) and its commands; `../ahaf_v2/ahaf_multiagent/V4.md` describes those options.
`V3_RESULTS.md` has the results and the command for each step; `../ahaf_v2/ahaf_multiagent/V3.md` describes the package options;
`ahaf_v3.patch` is the full difference from the original package (it includes the stage 5 fix). The revised manuscript is in `../ahaf_paper`.
