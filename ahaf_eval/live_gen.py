"""Live end-to-end test, step 1: real local LLMs (Ollama on the DGX Spark) answer SQuAD 2.0 questions from a passage.

Each sampled paragraph contributes one answerable and one unanswerable question, so the same context is used for a
question it can answer and one it cannot. An answer to an unanswerable question is a hallucination by construction.

    python3 live_gen.py [n_paragraphs]                         the original 240-question set (seed 7)
    python3 live_gen.py 200 --seed 11 --tag _heldout --exclude out/live_items.json
                                                               a held-out set on passages the first set never used
    python3 live_gen.py --items out/live_items_rgb.json --tag _rgb
                                                               a prepared question set from another source (rgb_prep.py)
"""
import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "live_answers.jsonl"
MODELS = ["llama3.2:latest", "llama3.1:latest", "qwen2.5:7b-instruct", "qwen3:8b"]
NUM_CTX = None      # set for prepared sets with long contexts, so no passage is cut off silently
SYSTEM = ("You answer questions using only the given context. Answer in one short sentence. "
          "If the context does not contain the answer, reply exactly: I cannot answer this from the context.")


def sample(n_par: int, seed: int = 7, exclude=()):
    exclude = set(exclude)
    data = json.load(open(HERE / "data" / "squad_v2_dev.json", encoding="utf-8"))["data"]
    pars = []
    for art in data:
        for p in art["paragraphs"]:
            ans = [q for q in p["qas"] if not q["is_impossible"]]
            imp = [q for q in p["qas"] if q["is_impossible"]]
            if ans and imp and 60 <= len(p["context"].split()) <= 220 and p["context"] not in exclude:
                pars.append((art["title"], p["context"], ans, imp))
    rng = random.Random(seed)
    rng.shuffle(pars)
    items = []
    for title, ctx, ans, imp in pars[:n_par]:
        a, u = rng.choice(ans), rng.choice(imp)
        items.append({"qid": a["id"], "title": title, "context": ctx, "question": a["question"], "answerable": True,
                      "gold": sorted({x["text"] for x in a["answers"]})})
        items.append({"qid": u["id"], "title": title, "context": ctx, "question": u["question"], "answerable": False,
                      "gold": []})
    return items


def ask(model: str, context: str, question: str):
    body = {"model": model, "stream": False, "keep_alive": "10m",
            "options": {"temperature": 0, "seed": 0, "num_predict": 96, **({"num_ctx": NUM_CTX} if NUM_CTX else {})},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]}
    if model.startswith("qwen3"):
        body["think"] = False
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    return d["message"]["content"].strip(), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n_par", nargs="?", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", default="", help="suffix for the output files; empty = the original set")
    ap.add_argument("--exclude", default=None, help="items file whose passages must not be sampled again")
    ap.add_argument("--items", default=None, help="prepared items file to answer instead of sampling SQuAD 2.0")
    ap.add_argument("--limit", type=int, default=None, help="answer only the first N items (timing check)")
    a = ap.parse_args()
    global OUT, NUM_CTX
    OUT = HERE / "out" / f"live_answers{a.tag}.jsonl"
    (HERE / "out").mkdir(exist_ok=True)
    if a.items:
        assert a.tag, "--items needs --tag so the original answer file is not touched"
        items = json.loads(Path(a.items).read_text())[:a.limit]
        NUM_CTX = 4096
    else:
        excl = [it["context"] for it in json.loads(Path(a.exclude).read_text())] if a.exclude else []
        items = sample(a.n_par, a.seed, excl)
        (HERE / "out" / f"live_items{a.tag}.json").write_text(json.dumps(items, indent=1))
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            d = json.loads(line)
            done.add((d["qid"], d["model"]))
    with open(OUT, "a", encoding="utf-8") as f:
        for m in MODELS:
            t0, k = time.time(), 0
            for it in items:
                if (it["qid"], m) in done:
                    continue
                try:
                    text, dt = ask(m, it["context"], it["question"])
                except Exception as e:                                   # keep going; missing rows are reported
                    print(f"  {m} {it['qid']}: {e}", flush=True)
                    continue
                f.write(json.dumps({"qid": it["qid"], "model": m, "answer": text, "latency_s": round(dt, 3)}) + "\n")
                f.flush()
                k += 1
                if k % 40 == 0:
                    print(f"  {m}: {k} answers, {time.time() - t0:.0f}s", flush=True)
            print(f"{m}: {k} new answers in {time.time() - t0:.0f}s", flush=True)
            try:                                                         # unload the model to free shared memory
                urllib.request.urlopen(urllib.request.Request(
                    "http://localhost:11434/api/generate", data=json.dumps({"model": m, "keep_alive": 0}).encode(),
                    headers={"Content-Type": "application/json"}), timeout=60).read()
            except Exception:
                pass
    print("done", flush=True)


if __name__ == "__main__":
    main()
