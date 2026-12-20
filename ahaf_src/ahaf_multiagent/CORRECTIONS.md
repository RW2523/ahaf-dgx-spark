# AHAF: improvements made and correction steps

## 1. Improvements implemented in the code (all tested: 61 tests pass)

| # | Problem found | Improvement | Where |
|---|---|---|---|
| 1 | With the paper's component definitions the HRS cannot exceed 70 (claim-level) or 30 (response-level F only), so the fixed Table VI bands leave the top bands empty | **HRS calibration (Section V-E-2 implemented).** Non-negative logistic weights for G, F, Q, C, plus data-driven band limits that meet a target unacceptable rate per band (Low ≤ 1%, Moderate ≤ 5%, High ≤ 20%, Critical ≤ 50%). The pipeline accepts the calibrated bands | `ahaf/calibration.py`, `AHAFConfig(bands=...)`, `Evaluator.weights` |
| 2 | The evaluators worked only on the Kaggle template claims | **Template-free text evaluators.** Answers are split into sentence claims and checked against the raw context by three model-free families (number, entity, overlap). AHAF now runs on any RAG data | `ahaf/text_eval.py` |
| 3 | No way to use the paper's validated detectors inside AHAF | **Detector plug-in.** `ResponseLevelEvaluator` turns any (context, answer) → risk scorer into an evaluator family (F = 100 × risk, Section V-E-1). Ships with scorers for MiniCheck, SummaC and an Ollama LLM judge | `ahaf/detectors.py` |
| 4 | No real-data test of the multi-agent design | **RAGTruth experiment.** 2,700 human-labelled test answers from six LLMs on 450 shared sources, so each source is a natural n = 6 request. Calibration is fitted on the train split and reported on test. Paired bootstrap CIs | `experiments/ragtruth/run_ragtruth.py` |
| 5 | The Kaggle result depended on a parser written for the dataset | **Template-free Kaggle re-run** | `experiments/kaggle_rag/run_template_free.py` |
| 6 | Minus signs were dropped in normalisation (found earlier on Kaggle) | Fixed, with a regression test | `ahaf/agents.py` |

The scorers for MiniCheck, SummaC and Ollama were written against those packages' public interfaces but could not
be run here (no model downloads in this environment). Run them locally before reporting their numbers.

## 2. New results

### RAGTruth (real LLM answers, human labels; test split, 450 sources × 6 models)

Detection with the three model-free families: AUROC 0.766–0.768 for each family and 0.768 for the median ensemble.
By task, AUROC is 0.70–0.71 on QA, 0.64 on Summary and 0.67–0.70 on Data2txt. For comparison, the paper's Stage A
gives MiniCheck AUROC 0.856, 0.867 and 0.726 on the RAGTruth subsets.

Release gate on test (approve only answers whose every sentence is supported):

| Configuration | Raw hallucination rate | Released | Hallucinated among released |
|---|---|---|---|
| GPT-4 alone | 9.3% | 47.1% | 2.4% |
| GPT-3.5 alone | 10.2% | 38.2% | 1.2% |
| Llama-2-70B alone | 38.0% | 20.4% | 13.0% |
| Llama-2-13B alone | 46.0% | 12.0% | 13.0% |
| Llama-2-7B alone | 50.2% | 14.2% | 28.1% |
| Mistral-7B alone | 55.8% | 23.3% | 23.8% |
| **AHAF multi-agent, n = 6** | (34.9% across all answers) | **58.0%** | **2.3%** |

Multi-agent minus the best single model (GPT-4), paired bootstrap 95% CIs:

- **Release rate:** +8.0 to +13.8 points. This advantage is real.
- **Residual hallucination rate:** −1.9 to +1.8 points, so no detectable difference.

Against each Llama-2 and Mistral model, the multi-agent configuration both releases more answers and has a lower
residual rate, with every CI excluding zero.

Calibration on train and test:

- **Weights:** the fitted weights (G 0.30, F 0.20, Q 0, C 0.50) did not change the AUROC (0.767 vs 0.768).
- **Low and Moderate bands:** these detectors cannot meet the 1% and 5% targets, so the calibrated Low and
  Moderate bands are empty.
- **Default bands:** with the default limits, the "Low" band contains 15.6% hallucinated answers on test, far
  above what "Release; record in ledger" implies.

### Kaggle without the template parser

| Evaluator family | F1 | AUROC |
|---|---|---|
| Number | 0.994 | 0.994 |
| Entity / overlap | 0.947 | 0.857 |
| Median ensemble | 0.947 | 0.857 |

The number family alone matches the earlier template result. The synthetic dataset's hallucinations are mostly wrong
numbers, so the dataset is easy and is not evidence of general accuracy.

### What this changes in the conclusions

1. **The demonstrated advantage of AHAF is availability at equal risk.** On real data, running several models and
   releasing only a fully supported answer answers more questions than the best single model, at the same residual
   hallucination rate.
2. **The ensemble is not automatically better.** A median over correlated lexical detectors did no better than the
   best single detector (RAGTruth), and worse on Kaggle. Evaluator diversity has to come from genuinely different,
   validated detectors.
3. **The default HRS bands are not safe as written.** They must be calibrated per domain before they decide
   anything, which is what Section V-E-2 already requires. The code now does it.

## 3. Correction steps for the paper (in order)

1. **Section V-E, HRS.** Add one sentence after Eq. (8), for example: "Because G and F are shares of the same
   claims, the HRS cannot exceed 70 with claim-level components, or 30 when F comes from a response-level
   detector; the limits of Table VI are therefore initial values that must be recalibrated (Section V-E-2)."
2. **Section V-C, Critical band.** Make it consistent with Table VI. Replace "unanimity or escalation in the
   Critical band" with "blocking for regeneration in the Critical band, as in Table VI".
3. **Section VII-I.** Add the RAGTruth result as the main evidence, as a short table like the one above plus the
   CI sentence. Keep the Kaggle result, but add that a generic number check alone reaches F1 0.994 there, so the
   dataset is easy.
4. **Abstract and Conclusion.** State the evidence-backed advantage: "on RAGTruth, the multi-agent configuration
   answered 58.0% of 450 test questions versus 47.1% for the best single model, at a residual hallucination rate of
   2.3% versus 2.4%". Do not claim detector superiority.
5. **Table XX (maturity scores).** The scores (AHAF 9.5/10) are author-assigned. Reviewers will challenge them.
   Either remove the table or replace it with the measured comparison above.
6. **Limitations.** Add three points:
   - the stage-5 median ensemble gave no gain with correlated detectors;
   - the calibrated Low and Moderate bands were empty with model-free detectors;
   - the MiniCheck and SummaC plug-ins have not yet been run inside AHAF.
7. **Fix the open items from the earlier review.**
   - Table XI (79%) versus text (78%) for closed-book pairs that got worse.
   - Co-author affiliations.
   - Check the print details of ref. [19].
   - Reconsider ref. [47] for the standard learning formulation, and ref. [5] for the "main reason" claim.
8. **Acknowledgment.** Disclose that Claude also drafted text in Section V-C and VII-I, drew Fig. 6, and wrote the
   evaluation code.
9. **Add the data sources.** Cite RAGTruth for the new experiment (already in the reference list as [56]), and
   state the code and data availability.

## 4. Experiments still needed to claim a detector advantage (run locally)

```bash
pip install minicheck summac          # see each package's README for model download
python experiments/ragtruth/run_ragtruth.py --data RAGTruth/dataset --detectors minicheck,summac,overlap
```

1. **Validated detectors.** Run MiniCheck and SummaC as AHAF evaluator families on RAGTruth test. Check three
   things:
   - whether the ensemble beats the best single detector;
   - whether the calibrated Low band becomes non-empty;
   - whether the multi-agent release advantage grows.
2. **HaluBench.** Repeat on HaluBench (Patronus AI), mapping its passage, answer and label columns into the same
   loader.
3. **Stage B under AHAF.** Run the paper's Stage B models through AHAF using the 100-answer human-annotated
   subset already proposed in Section IX.
4. **Uncertainty.** Report every comparison with paired bootstrap CIs, as `run_ragtruth.py` does.
