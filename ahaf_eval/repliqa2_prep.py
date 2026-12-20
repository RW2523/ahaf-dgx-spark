"""Second final test set: 300 RepLiQA documents (repliqa_3) that out/live_items_repliqa.json never used.

The first RepLiQA sample became a development set on 2026-12-19, when its stored answers were used to choose the
judge and the decision rule. This sample replaces it as the unseen test and is used ONCE, after out/next/v4_frozen.json.

    venv/bin/python repliqa2_prep.py        -> out/live_items_repliqa2.json
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SEED, N_DOCS = 97, 300
NOT_FOUND = "not found in the document"


def main():
    used = {i["context"] for i in json.loads((HERE / "out" / "live_items_repliqa.json").read_text())}
    d = pd.read_parquet(HERE / "data" / "RepLiQA" / "repliqa_3.parquet")
    by_topic, docs = defaultdict(list), {}
    for doc_id, g in d.groupby("document_id"):
        if g.document_extracted.iloc[0] in used:
            continue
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
            items.append({"qid": f"r2-{r.question_id}", "title": t, "context": r.document_extracted,
                          "question": r.question.strip(), "answerable": flag,
                          "gold": [r.answer] if flag else [], "evidence": r.long_answer if flag else ""})
    assert not ({i["context"] for i in items} & used)
    (HERE / "out" / "live_items_repliqa2.json").write_text(json.dumps(items, indent=1))
    w = sorted(len(i["context"].split()) for i in items)
    print(f"{len(items)} requests from {len(chosen)} documents ({len(docs)} unused documents available), {len(topics)} topics; "
          f"context words min {w[0]}, median {w[len(w) // 2]}, max {w[-1]}")


if __name__ == "__main__":
    main()
