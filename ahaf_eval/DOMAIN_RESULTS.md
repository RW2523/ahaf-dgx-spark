# AHAF on legal, medical and financial documents

Run on 2026-12-20 on the DGX Spark. Versions 3, 4 and 4-fast were tested with their settings exactly as frozen on
2026-12-14 and 2026-12-19. Nothing was tuned on these sets. The protocol
(`out/domain/domain_protocol.json`) was written before any answer was graded.

## Result

**The 10% target is met on all three kinds of document. The cost is high: version 4 withholds about a third of
the correct answers, and on contracts more than half.**

Each set has 300 requests, half of them unanswerable from the document given.

### Hallucinated share of released answers (the measure set in the protocol; target 10%)

| System | Legal (CUAD) | Medical (PubMedQA) | Financial (TAT-QA) | All 900 |
|---|---|---|---|---|
| AHAF as published | 22.7% | 46.9% | 42.2% | 39.3% |
| Version 3 | 3.4% | 30.7% | 15.5% | 18.5% |
| **Version 4** | **0.0%** | **3.2%** | **7.4%** | **4.3%** |
| **Version 4-fast** | **0.0%** | **2.7%** | **9.7%** | **5.3%** |

Version 3 fails the target on medical and financial text. Versions 4 and 4-fast pass on all three.

### Hallucinated per 100 requests, and correct per 100 answerable questions

| System | Legal | | Medical | | Financial | |
|---|---|---|---|---|---|---|
| | halluc. | correct | halluc. | correct | halluc. | correct |
| Best single model, no gate | 4.7 | 77.3 | 28.0 | 72.7 | 19.3 | 97.3 |
| AHAF as published | 12.3 | 84.0 | 40.7 | 92.0 | 34.3 | 94.0 |
| Version 3 | 1.0 | 57.3 | 15.3 | 69.3 | 8.0 | 87.3 |
| Version 4 | 0.0 | 46.0 | 1.0 | 61.3 | 3.3 | 84.0 |
| Version 4-fast | 0.0 | 48.7 | 1.0 | 71.3 | 5.0 | 92.7 |

"Best single model" is the one with the fewest hallucinated answers on that set (qwen3 8B on legal and medical,
llama3.1 on financial), chosen after the fact.

Version 4 against the published gate, all 900 requests, paired bootstrap: 27.7 fewer hallucinated answers per 100
requests (95% interval 24.8 to 30.7) and 13.1 fewer correct answers per 100 requests (10.8 to 15.6).

## What held

- **The Nemotron limits transferred.** They were set on Wikipedia, news and synthetic documents and held on
  contracts, abstracts and financial reports without change.
- **Nemotron stayed the best single detector.** Its ability to separate good from bad answers (1.0 is perfect) was
  0.940, 0.974 and 0.926 on the three sets. Version 3's combined check scored 0.918, 0.765 and 0.875.
- **The hardest case.** All four models answered an unanswerable question 49 times on the medical set. Version 4 let
  no hallucinated answer through in 46 of them; version 3 in 18; the published gate in 3. On the financial set the
  figures are 43, 30 and 1 of 53 (by the set's labels). On the legal set there were only 5 such requests and all
  three versions stopped all 5.
- **The ledger.** The chain and its outside anchor verified after every run.

## What did not hold

- **Version 3 does not transfer to medical text.** 30.7% of what it released was hallucinated. Its judges lose their
  footing there: the llama3.1 judge scored 0.477, which is no better than chance.
- **Correct answers.** On the test set used for version 4 (RepLiQA), it released 91.7 correct answers per 100
  answerable questions. Here it released 46.0, 61.3 and 84.0.
- **Version 4 is not better than version 4-fast.** With the same hallucination rate on legal and medical text,
  version 4-fast released more correct answers on every set and needs one model call for the check.

### Where the correct answers went (version 4, 150 answerable questions per set)

| | Legal | Medical | Financial |
|---|---|---|---|
| Released and correct | 69 | 92 | 126 |
| Released as a refusal because enough models refused | 27 | 2 | 1 |
| Stopped before release by stages 5 and 6 | 36 | 42 | 17 |
| Released, then cancelled by the Nemotron verifier | 18 | 14 | 6 |

On contracts the models themselves are part of the loss: each one alone refused 23 to 31 of the 150 answerable
questions.

## The financial set's labels are noisy

The financial figures above overstate hallucination for every system.

TAT-QA marks one paragraph as the source of each answer. The set made a question unanswerable by removing that
paragraph and checking that the reference wording was gone. Financial reports repeat themselves, so a neighbouring
paragraph or the table often still answers the question.

After the test I read every financial answer that version 3, 4 or 4-fast released on a question labelled
unanswerable: 28 questions. In 21 of them the answer is stated in the text the model was given. Recounted:

| System | Hallucinated by the labels | After the check | Share of released answers after the check |
|---|---|---|---|
| Version 3 | 24 | 6 | 3.9% |
| Version 4 | 10 | 1 | 0.7% |
| Version 4-fast | 15 | 1 | 0.6% |

This check was made after the results were known, by one reviewer, and only for these three systems. The rows for
the published gate and the single models could not be recounted and keep the label-based figures, so the financial
set should not be used to compare the gated versions with them. The list is in
`out/domain/finance_label_audit.json`; `python3 domain_audit.py` reproduces the table.

The three medical answers version 4 released on unanswerable questions were also read. All three draw a conclusion
the truncated abstract does not state, and stay counted as hallucinated.

## High-risk requests

The rows above use the standard limits. Stage 2 would send most of these questions to the stricter high-risk limits:
it flags 291 of the 300 medical questions, 158 of the 300 legal questions and 14 of the 300 financial questions.

| System, high-risk limits | Legal correct | Medical correct | Financial correct | Hallucinated per 100, all 900 |
|---|---|---|---|---|
| Version 4 | 16.7 | 5.3 | 30.7 | 0.4 |
| Version 4-fast | 44.7 | 67.3 | 91.3 | 1.7 |

Version 4 with its high-risk limits releases almost nothing on medical text. The cause is the high-risk limit it
inherits from version 3's stage 5, which was fitted on other documents.

## One model or four

| All 900 requests | Hallucinated per 100 | Correct per 100 answerable |
|---|---|---|
| Version 4, four models | 1.4 | 63.8 |
| Version 4, one model (llama3.1) | 1.0 | 58.9 |
| Version 4-fast, four models | 2.0 | 70.9 |
| Version 4-fast, one model (llama3.1) | 1.4 | 67.1 |

Four models released about 4 to 5 more correct answers per 100 than one, with slightly more hallucinated answers.
This difference was not tested for significance.

## A looser limit (information only, not a result)

After the test, version 4-fast was recounted at other limits. This uses the test sets themselves, so it shows where
to look and proves nothing.

| Limit (0 to 100) | Legal correct | Legal halluc. share | Medical correct | Medical halluc. share |
|---|---|---|---|---|
| 1 (frozen) | 48.7 | 0.0% | 71.3 | 2.7% |
| 5 | 59.3 | 1.1% | 86.7 | 3.7% |
| 10 | 61.3 | 1.1% | 89.3 | 4.3% |
| 30 | 67.3 | 1.9% | 92.7 | 6.1% |

The frozen limit looks stricter than these documents need. A limit set per kind of document could be fitted on the
reserve samples (`out/live_items_<set>_reserve.json`, 300 requests each, never read) and then confirmed on a new
draw.

## How the sets were built

`domain_prep.py`, seed 2026, 150 answerable and 150 unanswerable requests per set.

| Set | Source | Answerable | Unanswerable |
|---|---|---|---|
| Legal | CUAD v1, 510 commercial contracts, nine clause categories | A 450-word window around the labelled clause | The contract has no clause of that category (the dataset's own label); the window closest to the question |
| Medical | PubMedQA, expert-labelled yes/no questions | The structured abstract with its conclusion | The same kind of abstract with results and conclusion removed |
| Financial | TAT-QA, tables and notes from annual reports | Text-span questions whose paragraph is present | The paragraph that answers the question removed |

Answers come from the same four local models as before (llama3.2 3B, llama3.1 8B, qwen2.5 7B, qwen3 8B). The gate
is the package's own pipeline code, fed the stored answers and detector scores.

Grading: an answer that matches the reference by rule is correct; the rest were graded by the 32B model, and the 135
answers it was unsure about were read by hand before any gate was run (44 judged wrong, 91 acceptable). The rules
used are in `out/domain/hand_check_notes.md`.

## Limits of this test

- **One reviewer.** The hand checks were done by the AI assistant that built the test. No second person has
  reviewed them.
- **Small samples.** On the legal set version 4 released 69 answers and none was hallucinated. With 69 answers the
  true rate could still be as high as about 4%.
- **Constructed questions.** Only the legal set's unanswerable questions come from the dataset's own labels. The
  medical and financial ones were made by removing text, and the financial ones turned out noisy (above).
- **Medical questions are yes/no.** A model can be right by chance, and "correct" was judged on the conclusion
  drawn, not on the single word.
- **One document per request.** The document is handed to the system. Retrieval over a collection was not part of
  this test.
- **Stage 2 was not in the loop.** The headline rows use the standard limits for every request.

## Files

| File | Contents |
|---|---|
| `domain_prep.py`, `domain_eval.py`, `domain_audit.py` | Build the sets, run the test, recount the financial set |
| `out/domain/domain_protocol.json` | Protocol and file hashes, written before grading |
| `out/domain/test_<set>.json`, `test_rows_<set>.json` | Results and the outcome of every request |
| `out/domain/pooled.txt`, `sweep.txt`, `risk.txt` | All 900 requests together, the limit sweep, the stage 2 counts |
| `out/domain/hand_check_notes.md`, `finance_label_audit.json` | Hand-check rules and the financial label check |
| `out/live_items_<set>.json`, `out/live_answers_<set>.jsonl` | The requests and the four models' answers |

To reproduce from the stored answers and scores:

```bash
cd ahaf_eval
venv/bin/python domain_eval.py test legal
venv/bin/python domain_eval.py test medical
venv/bin/python domain_eval.py test finance
venv/bin/python domain_eval.py pooled
python3 domain_audit.py
```
