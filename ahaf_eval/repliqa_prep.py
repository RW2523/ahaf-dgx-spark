"""Final test set: RepLiQA (Monteiro et al., NeurIPS 2024 Datasets and Benchmarks), split repliqa_3.

The documents are invented, so a model cannot answer from memory, and the unanswerable questions were written by
human annotators for the same documents (the dataset answers them "The answer is not found in the document.").
One answerable and one unanswerable question is drawn from each of 300 documents, spread evenly over the topics.

This set is used ONCE, after out/v3_frozen.json has been written (see v3_eval.py).

    venv/bin/python repliqa_prep.py        -> out/live_items_repliqa.json
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SEED, N_DOCS = 41, 300
NOT_FOUND = "not found in the document"


def main():
    d = pd.read_parquet(HERE / "data" / "RepLiQA" / "repliqa_3.parquet")
    by_topic, docs = defaultdict(list), {}
    for doc_id, g in d.groupby("document_id"):
        una = g[g.answer.str.contains(NOT_FOUND, case=False)]
        ans = g[~g.answer.str.contains(NOT_FOUND, case=False)]
        if len(una) and len(ans):
            docs[doc_id] = (ans, una)
            by_topic[g.document_topic.iloc[0]].append(doc_id)
    rng = random.Random(SEED)
    for t in by_topic:
        by_topic[t].sort()
        rng.shuffle(by_topic[t])
    chosen, topics = [], sorted(by_topic)
    while len(chosen) < N_DOCS:
        for t in topics:
            if by_topic[t] and len(chosen) < N_DOCS:
                chosen.append((t, by_topic[t].pop()))
    items = []
    for t, doc_id in chosen:
        ans, una = docs[doc_id]
        for frame, flag in ((ans, True), (una, False)):
            r = frame.iloc[rng.randrange(len(frame))]
            items.append({"qid": f"rq-{r.question_id}", "title": t, "context": r.document_extracted,
                          "question": r.question.strip(), "answerable": flag,
                          "gold": [r.answer] if flag else [], "evidence": r.long_answer if flag else ""})
    (HERE / "out" / "live_items_repliqa.json").write_text(json.dumps(items, indent=1))
    w = sorted(len(i["context"].split()) for i in items)
    print(f"{len(items)} requests from {len(chosen)} documents, {len(topics)} topics; "
          f"context words min {w[0]}, median {w[len(w) // 2]}, max {w[-1]}")


if __name__ == "__main__":
    main()
