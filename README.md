# AHAF on the DGX Spark: updated code, tests and results

This repository holds the AHAF multi-agent package as received, the updated package with every change as an optional
setting, and the scripts and stored results behind each test run on an NVIDIA DGX Spark (December 2026).

The original package and the manuscript are the work of the AHAF authors (Rawal and Agrawal, Grambling State University).

## What is where

| Folder | What it holds |
|---|---|
| `ahaf_src/ahaf_multiagent/` | The package as received, unmodified. Every comparison uses it as the baseline. |
| `ahaf_v2/ahaf_multiagent/` | **The updated package.** All changes are in this copy and all are opt-in. |
| `ahaf_eval/` | Evaluation scripts, the stored answers and scores, and the result write-ups. |
| `ahaf_app/`, `ahaf_site/` | The web test bench (local server and static build). It runs the original package. |
| `ahaf_paper/` | The suggested manuscript revisions, the scripts that build them, and the list of changes. |

## What changed in the package

Each file below is in `ahaf_v2/ahaf_multiagent/`.

| Version | Change notes | Results | Difference from the original |
|---|---|---|---|
| Stage 5 fix | `STAGE5_FIX.md` | `ahaf_eval/STAGE5_FIX_RESULTS.md` | `ahaf_eval/stage5_fix.patch` |
| Version 3 | `V3.md` | `ahaf_eval/V3_RESULTS.md` | `ahaf_eval/ahaf_v3.patch` |
| Version 4 | `V4.md` | `ahaf_eval/V4_RESULTS.md` | compare `ahaf_v2` with `ahaf_src` |

By stage:

- **Stage 2, risk classification:** a language-model classifier beside the keyword list (`ahaf/risk.py`, `ahaf/grounding.py`).
- **Stage 3, retrieval:** the paper's Section IV.A design: keyword and vector search, rank fusion, a reranker
  (`ahaf/retrieval.py`).
- **Stage 4, generation:** a refusal is a recorded outcome, released as a fixed sentence (`ahaf/abstention.py`).
- **Stage 5, hallucination check:** the question reaches the check; detectors are fused (`ahaf/fusion.py`); a decision
  model can be the check (`ahaf/decision.py`).
- **Selection:** the answer forwarded comes from the model with the best measured reliability, not the lowest score.
- **Stages 6 and 7:** approvers can block unsupported claims; verifiers must use a detector stage 5 did not use.
- **Ledger:** signed block headers and the latest hash kept outside the ledger (`ahaf/ledger.py`).
- **Reporting:** every outcome is counted (`ahaf/report.py`).

With every option off, the updated package gives the same decisions as the original. The stage 5 fix results file
lists the checks.

## Setup

### 1. The package and its tests (no GPU needed)

```bash
cd ahaf_v2/ahaf_multiagent
python3 -m pip install -r requirements.txt pytest
python3 -m pytest tests -q          # 198 tests
python3 demo.py
```

The original package is tested the same way in `ahaf_src/ahaf_multiagent` (70 tests).

### 2. The evaluation (GPU and local models)

The evaluation ran on a DGX Spark (NVIDIA GB10, 121 GB unified memory, arm64). These items are not in the repository
and must be fetched first:

| Item | Where it goes | Source |
|---|---|---|
| Python environment for MiniCheck and the reader (Python 3.10) | `ahaf_eval/venv` | `ahaf_eval/requirements-venv.txt` |
| Python environment for the Nemotron models (Python 3.12, transformers 5.23 or later) | `ahaf_eval/venv_dec` | `ahaf_eval/requirements-venv_dec.txt` |
| Ollama with `llama3.2`, `llama3.1`, `qwen2.5:7b-instruct`, `qwen3:8b`, `qwen2.5vl:32b` | local Ollama | ollama.com |
| Ollama 0.40 or later with `qwen4:35b-a3b` (only for the Qwen 4 test) | `ahaf_eval/tools/ollama_new` | ollama.com |
| MiniCheck Flan-T5-Large, DeBERTa-v3-large SQuAD 2 reader | `ahaf_eval/models` | Hugging Face |
| Nemotron 3.5 Decision 8B, Rerank 1B, Embed 1B | `ahaf_eval/models` | Hugging Face (NVIDIA) |
| SQuAD 2.0, RGB, RepLiQA, RAGTruth, CUAD, PubMedQA, TAT-QA | `ahaf_eval/data` | their public releases |

The two requirements files are full package lists from the machine, so they include packages the scripts do not use.

The commands for every experiment are in `ahaf_eval/README.md` and at the end of each results file. The stored
answers, scores and grades are in `ahaf_eval/out`, so the result tables can be recomputed without running any model:

```bash
cd ahaf_eval
python3 show_results.py final              # the stored version 3 final test
venv/bin/python v4_eval.py dev             # versions 3 and 4 on the four development sets, from stored scores
```

Left out of `ahaf_eval/out` to keep the repository small: the MiniCheck input pairs (`live_pairs*.jsonl`), the
retrieval index, and logs. The scripts rebuild them.

### 3. The test bench

```bash
cd ahaf_app && ./run.sh          # then open http://127.0.0.1:8765
```

## Results in one table

Hallucinated answers per 100 requests. Half of the requests in each set cannot be answered from the document.

| Question set | Original | Stage 5 fix | Version 3 | Version 4 |
|---|---|---|---|---|
| SQuAD design set (240) | 30.4 | 11.3 | 4.2 | 2.1 |
| SQuAD held-out set (400) | 31.8 | 8.5 | 2.8 | 1.5 |
| RGB news (598) | 14.9 | 3.3 | 3.2 | 1.3 |
| RepLiQA, first sample (600) | 35.3 | 23.8 | 12.7 | 4.7 |
| RepLiQA, second sample (600) | 36.7 | 24.8 | 11.5 | 2.3 |

Only two cells are tests on unseen data: the first RepLiQA sample for version 3 and the second for version 4. On the
second sample, correct answers fell from 98.0 per 100 answerable (original) to 91.7 (version 4).

## Legal, medical and financial documents

Versions 3 and 4 were then tested, with their settings unchanged, on commercial contracts (CUAD), medical abstracts
(PubMedQA) and financial reports (TAT-QA), 300 requests each. Full write-up: `ahaf_eval/DOMAIN_RESULTS.md`.

Hallucinated share of released answers (target 10%):

| System | Legal | Medical | Financial |
|---|---|---|---|
| AHAF as published | 22.7% | 46.9% | 42.2% |
| Version 3 | 3.4% | 30.7% | 15.5% |
| Version 4 | 0.0% | 3.2% | 7.4% |
| Version 4-fast | 0.0% | 2.7% | 9.7% |

Version 4 meets the target on all three, and withholds many correct answers: it released 46.0, 61.3 and 84.0 correct
answers per 100 answerable questions, against 84.0, 92.0 and 94.0 for the published gate. The financial set's
"unanswerable" labels are noisy, which overstates its hallucination figures; see the write-up.

## Data sources

The stored question sets in `ahaf_eval/out` contain text from public datasets, used under their licences: SQuAD 2.0
(CC BY-SA 4.0), RGB, RepLiQA (CC BY 4.0), RAGTruth (MIT), CUAD (CC BY 4.0), PubMedQA (MIT) and TAT-QA (CC BY 4.0).

### The rebuilt financial set and stage 2 in the loop

The first financial set's "unanswerable" labels were flawed, so the set was rebuilt (table lookups with the table row
removed, every candidate checked by hand before any model answered) and the frozen test was run once on it: versions 4
and 4-fast released no hallucinated answer in 104 and 122 released answers, with 79.4 and 93.1 correct answers per 100
answerable questions. With the stage 2 risk classifier choosing the limits for each request, versions 3 and 4 release
almost nothing on medical text (6.7 correct per 100 answerable); version 4-fast barely changes (67.3). Details:
`ahaf_eval/DOMAIN2_RESULTS.md`. An interactive dashboard of every result, with the architecture flow of each version, is
published at https://rw2523.github.io/ahaf-dgx-spark/ from the `docs/` folder. `docs/EDITING.md` explains how to change
the drawing (one JSON file) and how to rebuild the result files.

## Known limits

- Four generators are no better than one once the decision model is in the gate.
- The frozen release limits keep hallucinations under the target on legal, medical and financial documents, but
  withhold a third of the correct answers there. They have not been calibrated per kind of document.
- With the high-risk limits, version 4 releases almost nothing on medical text.
- Answers graded by hand have had one reviewer.
