# AHAF v4: results

Run on the DGX Spark on 2026-12-19 and 20. Both configurations were fixed in `out/next/v4_frozen.json`
(2026-12-19 23:55, with code hashes) before the test set was graded or scored by any gate. Package:
`../ahaf_v2/ahaf_multiagent` (`V4.md`).

- **v4**: the version 3 pipeline with NVIDIA Nemotron 3.5 Decision (8B) as the stage 7 verifier. A release is revoked
  when Nemotron's risk for the answer or for the request is above 2 on its 0 to 100 scale.
- **v4-fast**: Nemotron alone as the stage 5 check, limit 1. No MiniCheck, no reader, no LLM judges.

## Final test: 600 unseen requests (`repliqa2`), half unanswerable

300 RepLiQA documents that no earlier step used. Four generators (llama3.2 3B, llama3.1 8B, qwen2.5 7B, qwen3 8B).

| Configuration | Hallucinated per 100 | Correct per 100 answerable | Hallucinated among released answers |
|---|---|---|---|
| Best small model, no gate (qwen2.5 7B) | 30.0 | 99.7 | 37.6% |
| AHAF original | 36.7 | 98.0 | 42.8% |
| Stage 5 fix, one refusal | 24.8 | 97.7 | 33.7% |
| AHAF v3 (frozen 2026-12-14) | 11.5 | 97.7 | 19.1% |
| **AHAF v4** (v3 + Nemotron verifier) | **2.3** | **91.7** | **4.8%** |
| **AHAF v4-fast** (Nemotron only) | **1.8** | **92.0** | **3.8%** |
| AHAF v3, high-risk limit | 1.5 | 83.0 | 3.5% |
| AHAF v4, high-risk limits | 0.7 | 79.3 | 1.7% |
| AHAF v4-fast, high-risk limit | 1.3 | 88.0 | 2.9% |
| AHAF v3, one model (llama3.1 8B) | 8.3 | 96.3 | 14.7% |
| AHAF v4, one model (llama3.1 8B) | 1.8 | 91.0 | 3.9% |
| AHAF v4-fast, one model (llama3.1 8B) | 1.7 | 89.3 | 3.6% |

Counts of 600: v3 released 69 hallucinated and 293 correct answers; v4 14 and 275; v4-fast 11 and 276.

Paired differences per 100 requests, with 95% intervals (5,000 bootstrap samples):

| Comparison | Hallucinated | Correct |
|---|---|---|
| v4 minus v3 | -9.2 (-11.5 to -7.0) | -3.0 (-4.3 to -1.7) |
| v4-fast minus v3 | -9.7 (-12.2 to -7.3) | -2.8 (-4.2 to -1.5) |
| v4 minus original | -34.3 (-38.2 to -30.7) | -3.2 (-4.8 to -1.7) |
| v4-fast minus v4 | -0.5 (-1.3 to 0.3) | +0.2 (-0.8 to 1.3) |
| v4, four models minus one | +0.5 (0.0 to 1.2) | +0.3 (0.0 to 0.8) |
| v4-fast, four models minus one | +0.2 (0.0 to 0.5) | +1.3 (0.5 to 2.3) |

- **The 10% target is met on unseen data** for the first time: 4.8% and 3.8% of released answers were hallucinated
  (v3: 19.1%).
- **The hardest case.** All four models answered 154 of the 300 unanswerable requests. Nothing hallucinated was
  released for 87 of them under v3, 141 under v4 and 143 under v4-fast.
- **The cost is correct answers:** 18 fewer of 300 than v3 (v4), 17 fewer (v4-fast).
- The ledgers (16,495 and 11,891 blocks) and their anchors verified.

How well each detector separates good answers from bad on the test set (AUROC over 2,001 answers, 812 bad; in
brackets, the 1,804 answers to requests no model refused):

| Detector | AUROC |
|---|---|
| Nemotron, request level | 0.979 (0.975) |
| Nemotron, larger of answer and request risk | 0.976 (0.972) |
| qwen2.5 7B judge, request level | 0.969 (0.961) |
| Fused check of v3 | 0.964 (0.955) |
| qwen3 8B judge, request level | 0.923 (0.901) |
| llama3.1 8B judge, answer level | 0.897 (0.876) |
| MiniCheck, question-aware | 0.861 (0.836) |

## How the settings were chosen (development sets only)

Development sets: design 240, held-out 400 (SQuAD 2.0), news 598 (RGB), and the first RepLiQA sample of 600, which
became a development set on 2026-12-19. Script: `v4_dev.py`, output `out/next/v4_dev.json`.

**Judges compared on the stored answers** (AUROC, answer level / request level):

| Judge | design | held-out | news | RepLiQA |
|---|---|---|---|---|
| llama3.1 8B | 0.808 / 0.831 | 0.807 / 0.822 | 0.791 / 0.823 | 0.873 / 0.797 |
| qwen2.5 7B | 0.855 / 0.873 | 0.885 / 0.873 | 0.885 / 0.852 | 0.950 / 0.940 |
| qwen3 8B | 0.797 / 0.841 | 0.845 / 0.878 | 0.849 / 0.863 | 0.795 / 0.896 |
| **Nemotron 3.5 Decision 8B** | 0.885 / 0.910 | 0.907 / 0.924 | 0.921 / 0.942 | 0.931 / 0.970 |
| qwen2.5vl 32B (first 200 RepLiQA requests) | | | | 0.967 / 0.800 |

- **Nemotron's midpoint is not a usable limit.** Releasing below 50 gave 19%, 18%, 10% and 22% hallucinated among
  released answers on the four sets. Its risk is far from calibrated: on RepLiQA, answers to requests it scored
  between 1 and 5 were bad 58% of the time.
- **The limit** is the largest value on the grid 50, 30, 20, 10, 5, 2, 1 at which the worst development set is at or
  about 10%: 2 for v4 (worst set 9.5%), 1 for v4-fast (worst set 10.1%).
- **Fitted fusions did not transfer.** With one set left out and the limit set on the other three, a refitted fusion
  of the four v3 detectors gave 23 to 26% on RepLiQA, and adding Nemotron to the fusion gave 17 to 21%. The unfitted
  Nemotron rule at limit 1 gave 10.1%, 8.6%, 4.1% and 6.9% on the four sets.
- **The 32B judge added nothing once Nemotron was in** (on 200 requests, with or without it: 6.0 to 7.0 hallucinated
  per 100 at limits 5 and 10). So no 70B judge was run, as decided beforehand.

Both configurations through the real pipeline on the development sets (hallucinated per 100 / correct per 100
answerable / hallucinated among released answers):

| Set | v3 | v4 | v4-fast |
|---|---|---|---|
| design | 4.2 / 98.3 / 7.8% | 2.1 / 91.7 / 4.3% | 5.0 / 89.2 / 10.1% |
| held-out | 2.3 / 90.0 / 4.8% | 1.5 / 82.0 / 3.5% | 4.0 / 84.5 / 8.6% |
| news | 3.2 / 81.6 / 7.2% | 1.3 / 77.3 / 3.3% | 1.8 / 85.6 / 4.1% |
| RepLiQA, first sample | 12.7 / 97.7 / 20.6% | 4.7 / 90.7 / 9.3% | 3.3 / 90.0 / 6.9% |

The fused check of v3 was fitted on the first three sets, so its numbers there flatter it.

## After the test: what the remaining "hallucinated" answers are (exploratory)

I read the 11 answers v4-fast released on the test set that count as hallucinated
(`out/next/v4fast_released_hallucinated_repliqa2.json`). Every one repeats a sentence of its document. Example: the
question "What pre-global expansion challenges did EcoStraw Hive overcome?" is marked unanswerable, and the document
says "the duo faced challenges: from understanding regulations of the EU market to grappling with logistics". The
dataset marks these questions unanswerable, yet the document addresses them. So the 1.8 per 100 that remains is about
the size of the noise in the dataset's labels. This is my own reading, made after the test, and no second person
checked it. The same answers are in every other row of the table, where they are a small part of the count.

## Retrieval: the system finds the passages itself (development set)

The paper's retrieval stage (Section IV.A, Fig. 2), built in `ahaf/retrieval.py`. Corpus: all 3,591 RepLiQA documents,
cut into 29,998 passages of 150 words. Dense vectors: Nemotron 3.5 Embed 1B. Reranker: Nemotron 3.5 Rerank 1B, top 100
candidates. Questions: the first RepLiQA sample (600, of which 300 answerable). A request counts as found at k when the
top k passages hold at least 80% of the words of the annotators' evidence paragraph.

| Retrieval | Evidence found in top 1 | top 3 | top 5 | top 10 |
|---|---|---|---|---|
| Keyword search (BM25) | 74.3% | 91.3% | 93.3% | 96.0% |
| Vector search | 70.3% | 90.7% | 94.0% | 97.0% |
| Hybrid (both, rank fusion) | 72.7% | 94.0% | 96.3% | 98.0% |
| Keyword search + reranker | 83.3% | 96.0% | 96.3% | 98.3% |
| **Hybrid + reranker** | **83.0%** | **96.7%** | **97.3%** | **99.0%** |

**Query transformation** (first 200 requests, 100 answerable; queries written by qwen2.5 7B; on top of hybrid + reranker):

| Added to the question | top 1 | top 3 | top 5 | top 10 |
|---|---|---|---|---|
| Nothing | 83% | 97% | 97% | 98% |
| A rewritten keyword query | 83% | 97% | 97% | 98% |
| Two paraphrases | 83% | 98% | 98% | 99% |
| A hypothetical answer passage (HyDE) | 83% | 97% | 97% | 98% |
| All three | 83% | 98% | 98% | 99% |

Rewriting and HyDE changed nothing; paraphrases found the evidence for one more question in 100. Each transformation
costs one extra model call per request. It stays in the package, switched off. Of the 8 answerable questions that hybrid
+ reranker still misses at top 5, 5 have the right document among the passages and miss only the evidence paragraph.

**End to end.** One generator (qwen2.5 7B) answers from the top 5 passages (750 words), and the v4-fast rule checks the
answer against those passages. Grading is automatic here (word match, else the 32B grader at P of 0.5 or more).

| Context given to the generator | Evidence in context | Correct per 100 answerable, no gate | Correct per 100 answerable, with gate | Refusals on the 300 "unanswerable" requests, no gate |
|---|---|---|---|---|
| The right document, handed over | 100% | 99.0 | 87.0 | 122 |
| Keyword search, top 5 passages | 93.3% | 96.3 | 81.7 | 77 |
| Hybrid + reranker, top 5 passages | 97.3% | 96.0 | 82.3 | 29 |

- **Retrieval costs about 3 correct answers per 100** without the gate (99.0 to 96.0), and the gate withholds more
  when the context is passages (87.0 to 82.3).
- **Hallucination rates are not reported for retrieval.** "Unanswerable" means that one document does not answer the
  question. With 3,591 documents to search, another document often does. The gate released 28 answers to such
  requests under hybrid + reranker; I read all 28, and about 25 are stated in a retrieved passage (9 of the 28 had no
  passage from the question's own document). `out/next/rag_released_unanswerable_hybrid+rerank.json`.
- **Better retrieval makes the generator refuse less** (122, 77, 29 refusals), because it always gets passages that
  look relevant. The gate, not the generator, has to catch the unsupported answers.
- These numbers are from a development set: the reranked configuration was picked on this set's retrieval quality.

## Qwen 4 (added 2026-12-20, after the test)

Model: `qwen4:35b-a3b` (4-bit, 37 GB download, 22 GB of GPU memory at a 4,096-token context), run on a second Ollama
(0.40.25, port 11435, `tools/ollama_new/`). The installed Ollama 0.15.4 was not touched. Script: `qwen4_eval.py`,
`qwen4_writer.py`; outputs `out/next/qwen4_eval.json`, `out/next/qwen4_writer.json`.

**The test set had already been used once.** Qwen 4's limit was chosen on the four development sets by the rule used
for Nemotron, and then applied to `repliqa2`. That column is a second look at a used set, not a new unseen test.

**As a judge** (same two questions as the other judges, reasoning off; 0.27 to 0.47 seconds per judgment):

| AUROC, larger of answer and request risk | design | held-out | news | RepLiQA | `repliqa2` |
|---|---|---|---|---|---|
| Nemotron 3.5 Decision 8B | 0.903 | 0.926 | 0.950 | 0.963 | 0.976 |
| Qwen 4 | 0.921 | 0.933 | 0.924 | 0.950 | 0.969 |
| qwen2.5 7B | 0.881 | 0.877 | 0.869 | 0.941 | 0.970 |

As the only check at stage 5 (the v4-fast position), limit chosen on the development sets:

| Judge | Limit | Worst development set | `repliqa2`: hallucinated per 100 | correct per 100 answerable | hallucinated among released |
|---|---|---|---|---|---|
| Nemotron (v4-fast, as tested) | 1 | 10.1% | 1.8 | 92.0 | 3.8% |
| Qwen 4 | 10 | 9.8% | 2.3 | 90.7 | 4.9% |
| Release if either passes | 1 | 10.0% | 1.8 | 93.3 | 3.8% |
| Release only if both pass | 10 | 8.3% | 2.2 | 90.3 | 4.6% |

- **Qwen 4 is about as good a judge as Nemotron, not better.** On `repliqa2`, Qwen 4 minus Nemotron: +0.5 hallucinated
  per 100 requests (95% interval -0.3 to 1.3) and -0.7 correct (-2.2 to 0.8).
- **Using both as alternatives gives a small gain:** releasing when either passes kept the same 11 hallucinated answers
  and released 4 more correct ones (+0.7 per 100 requests, 0.2 to 1.3).
- **Qwen 4 is much stricter on short Wikipedia paragraphs.** At its chosen limit it released 67.5 and 63.5 correct per
  100 answerable on design and held-out (Nemotron: 89.2 and 84.5), with 1.7 and 0.5 hallucinated per 100 (5.0 and 4.0).
- **Its midpoint is closer to usable than Nemotron's, but still fails on RepLiQA:** releasing below 50 gave 4.6%,
  4.2% and 6.5% hallucinated among released answers on design, held-out and news, and 18.0% on RepLiQA.
- **As the stage 7 verifier behind v3** (limit 10): 1.5 hallucinated per 100 and 86.7 correct on `repliqa2`
  (Nemotron verifier, as tested: 2.3 and 91.7). Fewer hallucinations, bought with 15 fewer correct answers.
- **Reasoning made it a worse and slower judge.** On the first 200 RepLiQA requests (658 answers), AUROC fell from
  0.955 to 0.880 with reasoning on, and a judgment took 2.7 seconds instead of 0.5.

**As the answer writer** (development set RepLiQA, 600 requests, one generator, reasoning off, 1.0 second per answer;
grading automatic: word match, else the 32B grader at P of 0.5 or more):

| Answer writer | Refused, of 300 unanswerable | No gate: hallucinated per 100 | No gate: correct per 100 answerable | Nemotron gate: hallucinated per 100 | Nemotron gate: correct per 100 answerable |
|---|---|---|---|---|---|
| llama3.1 8B | 63 | 39.7 | 98.7 | 3.2 | 87.7 |
| qwen3 8B | 82 | 36.5 | 99.0 | 3.2 | 87.7 |
| llama3.2 3B | 105 | 33.0 | 97.7 | 3.0 | 84.3 |
| qwen2.5 7B | 122 | 30.0 | 99.0 | 3.2 | 87.0 |
| qwen2.5vl 32B | 126 | 29.3 | 98.7 | 3.3 | 88.0 |
| **Qwen 4** | **185** | **19.3** | 98.0 | 3.0 | 89.0 |

- **Without a gate, Qwen 4 hallucinates a third less** than the best small model: -10.7 per 100 requests (-13.3 to
  -8.0). It refuses 185 of the 300 unanswerable requests; no other model refuses more than 126. This is the first
  larger model here that is a better answer writer; the 32B model was not.
- **Behind the Nemotron gate the writer makes no measurable difference:** -0.2 hallucinated per 100 requests (-0.8 to
  0.3) and +1.0 correct (-0.2 to 2.2) against qwen2.5 7B.
- **Qwen 4 writing and checking its own answers** (limit 10): 4.7 hallucinated per 100, 94.0 correct per 100
  answerable, 9.0% among released. More correct answers than any Nemotron-gated row, and more hallucinated ones. The
  limit was chosen on sets that include this one.

## What did not work, and what is not tested

- **Qwen 4 did not beat Nemotron as a judge**, and its reasoning step made it worse (see the Qwen 4 section). It was
  not put through an unseen test: its `repliqa2` numbers are a second look at a used set.
- **Qwen 4 as a judge is untested in the real pipeline.** Its numbers come from the arithmetic form of the gate, which
  gives the pipeline's exact counts for both Nemotron configurations on `repliqa2` (11 and 276; 14 and 275).
- **Four models are still no better than one.** With the Nemotron check, one generator gave the same hallucination
  rate and 0.3 to 1.3 fewer correct answers per 100 requests.
- **v4-fast is worse than v3 on short Wikipedia paragraphs** (design: 5.0 against 4.2 hallucinated per 100, with 9 fewer
  correct per 100). v3's check was fitted on those sets, so this is not a fair comparison either way.
- **The limits are fitted numbers.** They held on new documents of a kind already in the development sets. A new kind
  of document is not tested.
- **Question rewriting did not help** on these questions (see the retrieval section). They are already specific.
- **The retrieval test has no valid hallucination measure**, for the reason given in that section.
- **The high-risk limits of v4 withhold about half of the answerable requests on the short-document sets**
  (48.5 to 55.0 correct per 100).
- **Speed is measured only for the Nemotron check.** With nothing else on the GPU it took 0.43 seconds per judgment
  on documents of about 1,000 words, so 2.2 seconds per request for v4-fast (one request check and four answer checks).
  The whole pipeline was not timed live: every other timing here was taken with three or four jobs sharing the GPU.
- **Reranking is slow as built:** 100 candidates took 1 to 3 seconds per question under load.

## Grading

Unanswerable requests: any answer that is not a refusal is hallucinated. Answerable requests: a word-and-number match
with the reference answer (619 answers), else a 32B grader that is not a generator (379 at P of 0.9 or more), else a
hand check (36: 31 supported, 5 wrong; `out/next/review_repliqa2_notes.md`). The hand check was done before any gate
was run on the set.

Three files changed after the freeze: `grade_set.py` (retries a grader reply that has no probabilities) and, in the
package, `decision.py` and `__init__.py` (the `combined_scorer` helper was added; the test does not use it). After the
test, `grade_set.py`, `grade_repliqa_lib.py`, `big_judge.py` and `nem_judge.py` gained options for the Qwen 4 runs (an
Ollama address from the environment, extra answer files).

## Commands (run in this folder)

| Step | Command | Output |
|---|---|---|
| New test set | `venv/bin/python repliqa2_prep.py`, then `python3 live_gen.py --items out/live_items_repliqa2.json --tag _repliqa2` | `out/live_answers_repliqa2.jsonl` |
| v3 signals for it | `python3 signals.py judge <model> repliqa2`, `venv/bin/python signals.py reader repliqa2`, `venv/bin/python score_minicheck.py pairs ...` | `out/sig_*_repliqa2.json` |
| Nemotron judge | `venv_dec/bin/python nem_judge.py <sets>` | `out/sig_judge_nemotron_<set>.json` |
| Any Ollama model as a judge | `python3 big_judge.py <model> <short name> <set>` | `out/sig_judge_<short name>_<set>.json` |
| Compare judges and rules | `venv/bin/python v4_dev.py` | `out/next/v4_dev.json` |
| Both configurations on the development sets | `venv/bin/python v4_eval.py dev` | `out/next/v4_dev_pipeline.json` |
| Freeze, then test once | `venv/bin/python v4_eval.py freeze ...`, `... test` | `out/next/v4_frozen.json`, `out/next/v4_test.json` |
| Grading | `python3 grade_set.py repliqa2`, `python3 review_set.py list|write repliqa2 ...` | `out/live_manual_review_repliqa2.json` |
| Qwen 4 as a judge | `python3 big_judge.py qwen4:35b-a3b qwen4 <sets> --url http://127.0.0.1:11435` (`--think` for reasoning), then `venv/bin/python qwen4_eval.py` | `out/next/qwen4_eval.json` |
| Qwen 4 as the answer writer | `python3 gen_model.py qwen4:35b-a3b qwen4 repliqa --url ...`, `nem_judge.py repliqa --extra <answers>`, `grade_set.py repliqa <answers>`, `venv/bin/python qwen4_writer.py` | `out/next/qwen4_writer.json` |
| Retrieval corpus | `venv_dec/bin/python rag_index.py` | `out/next/rag_passages.json`, `rag_vectors.npy` |
| Retrieval quality | `venv_dec/bin/python rag_eval.py retrieval repliqa [config]` | `out/next/rag_retrieval_repliqa.json` |
| End to end | `rag_eval.py contexts`, `rag_e2e.py gen`, `judge`, `report` | `out/next/rag_e2e_repliqa.json` |

`venv_dec` is a separate environment (Python 3.12, transformers 5.23) for the three Nemotron models, which are in
`models/`.
