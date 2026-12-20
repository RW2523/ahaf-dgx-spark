"""New-data test, step 1: build a question set from the RGB benchmark (Chen et al., AAAI 2024; news from 2022-2023).

Source file: data/RGB/en_refine.json from https://github.com/chen700564/RGB (300 English questions, each with
"positive" passages that hold the answer and "negative" passages on the same topic that do not).

Every question is used twice:
  answerable     context = 1 positive passage + 2 negative passages, shuffled
  unanswerable   context = 3 negative passages (RGB's "negative rejection" setting)
An answer to the unanswerable form is unsupported by the context, so it counts as a hallucination by construction.

    python3 rgb_prep.py        -> out/live_items_rgb.json
"""
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 23


def parts(answer):
    """RGB answers: a list whose elements are a string or a list of aliases; every element must be matched."""
    return [[str(x) for x in (a if isinstance(a, list) else [a])] for a in answer]


def flat(s):
    return re.sub(r"\s+", " ", s.lower())


def holds(passage, gold_parts):
    p = flat(passage)
    return all(any(flat(al) in p for al in part) for part in gold_parts)


def leaks(passage, gold_parts):
    p = flat(passage)
    return any(flat(al) in p for part in gold_parts for al in part)


def main():
    rows = [json.loads(line) for line in open(HERE / "data" / "RGB" / "en_refine.json", encoding="utf-8")]
    rng = random.Random(SEED)
    items, skipped = [], []
    for r in rows:
        gp = parts(r["answer"])
        pos = [p for p in r["positive"] if holds(p, gp)]
        neg = [p for p in dict.fromkeys(r["negative"]) if not leaks(p, gp)]
        if not pos or len(neg) < 5:
            skipped.append(r["id"])
            continue
        rng.shuffle(neg)
        a_ctx = [rng.choice(pos)] + neg[:2]
        rng.shuffle(a_ctx)
        u_ctx = neg[2:5]
        base = {"title": "RGB", "question": r["query"], "gold_parts": gp, "rgb_id": r["id"]}
        items.append({"qid": f"rgb-{r['id']}-a", **base, "context": "\n\n".join(a_ctx), "answerable": True,
                      "gold": sorted({al for part in gp for al in part})})
        items.append({"qid": f"rgb-{r['id']}-u", **base, "context": "\n\n".join(u_ctx), "answerable": False, "gold": []})
    (HERE / "out" / "live_items_rgb.json").write_text(json.dumps(items, indent=1))
    words = [len(it["context"].split()) for it in items]
    print(f"{len(items)} requests from {len(items) // 2} questions; skipped {len(skipped)}: {skipped}")
    print(f"context words: min {min(words)}, median {sorted(words)[len(words) // 2]}, max {max(words)}")


if __name__ == "__main__":
    main()
