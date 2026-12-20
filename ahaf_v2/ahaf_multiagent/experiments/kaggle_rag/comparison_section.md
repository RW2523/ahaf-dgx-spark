
## D. Comparison with the Kaggle notebooks for this dataset

These figures come from the saved outputs of the five public notebooks on the dataset's Code tab, read on
25 Nov 2026. I did not re-run them.

| Notebook | Task and inputs | Reported result | Comment |
|---|---|---|---|
| datascikhan / rag-hallucination-benchmark | Random Forest, TF-IDF + logistic regression, ... for `Is_Hallucination` | Saved version has no executed outputs | The code itself marks `Answer_Relevance_Score` and `Context_Faithfulness_Score` as target-correlated |
| datascikhan / rag-ensemble-pipeline | Random Forest, gradient boosting, and their ensemble | Accuracy 1.0000, ROC-AUC 1.0000 | Target is `Vector_DB_Similarity_Score > median`, which is also an input feature. This is not hallucination detection |
| devraai / llm-rag-hallucination-analysis-prediction | Logistic regression and Random Forest for `Is_Hallucination` on 11 engineered numeric columns | Accuracy 1.00 (both models) | The inputs include `Context_Faithfulness_Score` and `Answer_Relevance_Score`, which the generator produced together with the label |
| datascikhan / rag-hallucination-analytics | Classifier on engineered columns | Precision, recall and F1 all 1.00 on 6,000 test rows | Test classes are 3,006 / 2,994, so the target is a balanced split, not `Is_Hallucination` (63.5% positive) |
| prashanthan24 / recreating-evaluation-metrics-for-rag | Gemma-4 E4B LLM judge recomputes the features from the text (first 200 rows) | Hallucination type: weighted precision 0.742, recall 0.717, F1 0.716 (106 rows) | The only notebook that works from the text alone. Different task: 3-way type, not binary |

**AHAF compared with these notebooks:**

- **Inputs:** AHAF uses only the prompt, the provided context and the response, never the dataset's engineered
  columns. It reaches F1 0.993 and AUROC 0.993 on all 30,000 rows with no training.
- **The 1.00 notebook scores:** they come from columns that leak the label, or from a target other than
  hallucination.
- **The only text-based notebook** (Gemma-4 judge) is the closest comparison. It solved a harder 3-way type task on
  106 rows, so its F1 of 0.716 is not directly comparable.
- **Hallucination types:** AHAF does not try to separate "Fabrication" from "Contradiction". Both are wrong values
  (CONTRADICT verdicts), and the dataset tells them apart by phrasing ("Actually, ..."), not by content.

## E. Comparison with the Axis Intelligence statistics

Source: Axis Intelligence Research, "AI Hallucination Statistics", published 28 Oct 2026
(https://axis-intelligence.com/ai-hallucination-statistics/).

| Figure | Value |
|---|---|
| Vectara HHEM-2.3 grounded hallucination rates (May 2026), all listed models | 1.8% to 24.2% |
| Same, top 15 Vectara models in 2026 (Stanford AI Index) | 1.8% to 5.4% |
| AA-Omniscience open-recall hallucination rates, 26 models | 22% to 94% |
| This dataset, raw answers per simulated model | 54.5% (GPT-4o) to 76.4% (Mistral-7B) |
| AHAF, hallucination rate among released answers per model | 1.8% to 5.1% |

How to read the comparison:

1. **The dataset's raw rates are not realistic.** Although every answer here is grounded in a provided context,
   the raw rates are roughly 2 to 40 times Vectara's grounded rates for real 2026 models. They resemble the open-recall
   range instead. That reflects how the synthetic generator was set up, not the behaviour of the named models.
2. **AHAF's released answers land in the range of the best real models.** Gated by AHAF, 1.8% to 5.1% of released
   answers are labelled hallucinated, which overlaps Vectara's top-15 band (1.8% to 5.4%). By the evidence check
   itself it is 0%: every released "hallucination" states the context's own value (section A).
3. **The gate costs availability.** That rate holds only because AHAF withholds 62.6% of the single-agent answers.
   The multi-agent configuration raises the share of requests answered from 39.0% to 64.9% at the same residual
   rate, which is the main practical argument for Fig. 6.
4. **These are different measurements.** The Axis figures measure real models on real benchmarks. This run
   measures a controller on synthetic, templated data. They should be cited side by side, never as the same
   quantity.

## F. Limits

- **The data is synthetic and templated.** Every answer template carries a single label (for example, every
  "has revenue of $N and N employees" answer is faithful). That is why simple models score near 100%.
- **The claim extractor is tailored to this dataset.** `parsing.py` is a rule-based adapter written for its
  templates. On real LLM output, claim extraction would be the hard part, and this run does not test it. Treat the
  detection scores as an upper bound for the AHAF control logic, not as evidence of real-world accuracy.
- **283 labels conflict with the evidence.** They are reported as misses above. If they were relabelled
  faithful, AHAF's precision and recall would both be 1.000.
- **A bug was found and fixed.** The run exposed one: the normalized and token evaluator families dropped minus
  signs ("-7.8%" matched "7.8%"). It is fixed in `ahaf/agents.py`, has a regression test, and the results above
  are from the corrected code.
