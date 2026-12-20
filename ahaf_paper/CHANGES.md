# What changed in the manuscript

Base: `HallucinationAHAF_Rawal_11-25-2026.pdf` (22 pages). Revision: `AHAF_revised_manuscript.docx` / `.pdf` (31 pages).

## Needs your decision before submission

1. **Acknowledgment.** The original says the authors reviewed and verified everything. That is not yet true for this
   draft, so the sentence is replaced by a bracketed note. Restore it after your review.
2. **Repository address** in "Data and Code Availability" is a placeholder.
3. **Length.** 31 pages. If the venue has a limit, cut first: the Appendix (synthetic Kaggle test), Section III-B
   (Rademacher complexity is used only for the bound in III-D), and Tables XIII to XVI.
4. **Stage A and B results are carried over, not re-run.** Their raw data was not among the files provided.
5. **Second reviewer.** One reviewer (Claude) checked the doubtful answers of the final test. A person should repeat it:
   `ahaf_eval/out/live_manual_review_repliqa.json`, entries with `"by": "hand"`.

## Claims that had to change

| Original claim | Why | Now |
|---|---|---|
| The multi-agent configuration's demonstrated advantage is availability at equal risk | It compared configurations at one fixed limit. With the same number of answers released, six models match the best single model on RAGTruth, and four match it on RepLiQA | No quality advantage at equal coverage; the case rests on refusals, resilience and the record (VII-I, VII-K, VIII-D) |
| The ledger makes any later change detectable | Seven of nine tested changes passed verification once hashes were recomputed | Full-header signatures and an external anchor; nine of nine detected, with the limit stated (V-J, VII-L) |
| The lowest median HRS is forwarded | It favours the answer the detector misjudged most (Eq. 9) | Score decides what may be released, measured reliability decides which answer (V-I) |
| A quorum guards against approver error | Automated approvers applied one rule to one number: 0 of 3,150 votes split | Holds only if approvers judge different evidence (VII-L) |
| HRS bands authorize actions | A share lets an answer with 80% invented claims pass; upper bands unreachable | Analysis in III-F, two corrections and an unsupported-claim rule in V-E |

## New material

- **Theory:** III-E (when more generators help or hurt), III-F (what a share-based score misses), III-G (release limit with a guarantee).
- **Method:** V-G to V-J (refusal as outcome, fused check, choice of answer, ledger), Fig. 7.
- **Evaluation:** VI-F protocol; VII-I equal coverage; VII-J development and ablations; VII-K final test on RepLiQA; VII-L assurance mechanisms.
- **Related work:** II-E, II-F and 12 references [62] to [73], each checked against its publisher or arXiv page.
- **Discussion, guidance, limitations, conclusion, abstract, contributions** rewritten to match the evidence.

## Kept as it was

Sections II-A to II-D, III-A to III-D, IV, VI-A to VI-E, VII-A to VII-H, V-F and VIII-A to VIII-C are the original text, tables and
figures. Tables and figures are renumbered. The synthetic Kaggle test moved to the Appendix.

Rebuild: `python3 fig_flow.py && python3 fig_results.py && python3 new_results_b.py`. Every new number is read from `ahaf_eval/out/`.
