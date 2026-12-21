# Hand check of the domain sets (2026-12-20, before any gate was run)

One reviewer: the AI assistant that built the test. It saw the question, the reference answer, the evidence and the
answer, and looked up the context where the reference alone did not settle it. It did not see which system released
an answer. Lists: `review_medical_list.txt`, `review_finance_list.txt`; the legal list is printed by
`python3 review_set.py list legal`.

| Set | Answers the grader gave P < 0.9 | Judged wrong | Judged acceptable | of these, partial |
|---|---|---|---|---|
| legal | 36 | 13 | 23 | 12 |
| medical | 52 | 15 | 37 | 14 |
| finance | 47 | 16 | 31 | 5 |

Rules applied:
- An answer is acceptable when it gives the information asked and agrees with the reference or with the context.
- **Finance:** an answer read correctly from the table counts as acceptable even where the dataset's reference comes
  from a note (for example the chief executive's total compensation, the change in gross profit in dollars).
- **Medical:** an answer whose content matches the abstract's results counts as acceptable even where its "yes" or
  "no" differs from the dataset label because of how the question is framed; an answer that draws the opposite
  conclusion is wrong.
- **Legal:** a number or date that the clause does not state (a notice period taken from a payment term, a filing date
  given as the expiry date) is wrong.
- An answer that only says it cannot tell is marked wrong here, so that it is counted as a refusal and not as correct.
