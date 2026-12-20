"""Grade answers to answerable questions of a RepLiQA-style set against the annotators' answer, as grade_repliqa.py did for the
first sample: a strict word-and-number rule first, then a 32B local model that is not a generator gives P(correct) from
the reference answer and its evidence paragraph. Answers with P < 0.9 go to a hand check (review_set.py).

    python3 grade_set.py <set> [extra answers .jsonl ...]      -> out/<set>_grades.json
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ahaf_v2" / "ahaf_multiagent"))
from ahaf import AbstentionDetector                                   # noqa: E402
from ahaf.agreement import informative                                # noqa: E402
from grade_repliqa_lib import PROMPT, p_yes                           # noqa: E402
from signals import GEN, OUT, REFUSAL, akey, answers, items           # noqa: E402

GRADER = "qwen2.5vl:32b"


def grader(prompt):
    """P(correct) from the 32B grader. A reply that carries no token probabilities is asked for once more; if it still
    has none the answer gets 0.5, which sends it to the hand check."""
    for _ in range(2):
        try:
            return p_yes(GRADER, prompt)
        except (KeyError, IndexError):
            continue
    return 0.5


def main():
    name, extra = sys.argv[1], sys.argv[2:]
    P = OUT / f"{name}_grades.json"
    g = json.loads(P.read_text()) if P.exists() else {}
    ans, more, REF = answers(name), {}, AbstentionDetector()
    for f in extra:                                                   # further answers to grade: {"qid", "answer"} per line
        for line in Path(f).read_text().splitlines():
            d = json.loads(line)
            more.setdefault(d["qid"], set()).add(d["answer"])
    k0 = len(g)
    for it in items(name):
        if not it["answerable"]:
            continue
        for a in {ans[(it["qid"], m)] for m in GEN if (it["qid"], m) in ans} | more.get(it["qid"], set()):
            k = akey(it["qid"], a)
            if k in g or REFUSAL.match(a.strip()) or REF.is_abstention(a):
                continue
            wg, ng = informative(it["gold"][0], it["question"])
            wa, na = informative(a, it["question"])
            if (wg or ng) and ng <= na and (len(wg & wa) / len(wg) if wg else 1) >= 0.75:
                g[k] = 2.0                                            # clear match by words and numbers: no model needed
                continue
            g[k] = round(grader(PROMPT.format(q=it["question"], g=it["gold"][0], e=it["evidence"], a=a)), 4)
            if len(g) % 50 == 0:
                P.write_text(json.dumps(g))
    P.write_text(json.dumps(g))
    urllib.request.urlopen(urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate", data=json.dumps({"model": GRADER, "keep_alive": 0}).encode(),
                                                  headers={"Content-Type": "application/json"}), timeout=60).read()
    print(f"grading {name}: {len(g) - k0} new, {len(g)} in all; by rule {sum(v == 2 for v in g.values())}, grader P >= 0.9 {sum(0.9 <= v < 2 for v in g.values())}, "
          f"to hand check {sum(v < 0.9 for v in g.values())}")


if __name__ == "__main__":
    main()
