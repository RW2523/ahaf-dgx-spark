# Hand check of the rebuilt financial set (2026-12-20, before any gate was run)

One reviewer: the AI assistant that built the test. Same rules as `out/domain/hand_check_notes.md`. It saw the question,
the reference answer, the evidence and the answer, and looked up the context where the reference did not settle it. It
did not see which system released an answer; no gate had been run on this set.

| Answers graded | By rule | Grader P >= 0.9 | Hand-checked (P < 0.9) | Judged wrong | Judged acceptable | of these, partial |
|---|---|---|---|---|---|---|
| 408 | 329 | 48 | 31 | 14 | 17 | 12 |

Calls that could have gone the other way, all counted as acceptable (partial):
- "What does Autodesk consider the monetary rewards given to partners as?" The reference is the balance-sheet treatment.
  Four answers gave the revenue treatment, which the text states.
- "What was the defined benefit pension plans as of January 31, 2019?" Two answers gave the funded share (88%), which the
  text states; the reference gives the benefit obligation.
- "What adjustments are made by the company for deferred tax asset and liabilities?" One answer gave the valuation
  allowance from the table.

Counted as wrong although close: "The profit on ordinary activities before taxation is $16.8M" (the item is right, the
figure is not in the document).

The label check of the candidates, made before any model answered, is in `label_check.json`: 195 candidates read, 63
rejected, 132 pairs kept; one more pair was dropped by the worked-out rule (`finance2_worked_out.json`), leaving 131
pairs, 262 requests.
