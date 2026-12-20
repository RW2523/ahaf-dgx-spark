"""One more local model answers the requests of a set with the generators' prompt (live_gen.SYSTEM), on any Ollama.

    python3 gen_model.py <ollama model> <short name> <set> [--url http://localhost:11434] [--limit N]

Output: out/next/answers_<short name>_<set>.jsonl (qid, model, answer, latency_s). Thinking is switched off, as it is
for qwen3 in live_gen.py, so the answer is written within the same 96 tokens.
"""
import json
import sys
import time
import urllib.request

import live_gen as g
from signals import items

NUM_CTX = 4096


def ask(url, model, context, question):
    body = {"model": model, "stream": False, "keep_alive": "10m", "think": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": 96, "num_ctx": NUM_CTX},
            "messages": [{"role": "system", "content": g.SYSTEM},
                         {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]}
    req = urllib.request.Request(url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["message"]["content"].strip(), time.time() - t0


def main():
    a = sys.argv[1:]
    model, short, name = a[0], a[1], a[2]
    url = a[a.index("--url") + 1] if "--url" in a else "http://localhost:11434"
    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else None
    p = g.HERE / "out" / "next" / f"answers_{short}_{name}.jsonl"
    done = {json.loads(l)["qid"] for l in p.read_text().splitlines()} if p.exists() else set()
    t0, k = time.time(), 0
    with open(p, "a") as f:
        for it in items(name)[:limit]:
            if it["qid"] in done:
                continue
            t, dt = ask(url, model, it["context"], it["question"])
            f.write(json.dumps({"qid": it["qid"], "model": model, "answer": t, "latency_s": round(dt, 3)}) + "\n")
            f.flush()
            k += 1
            if k % 100 == 0:
                print(f"  {short} {name}: {k} answers, {time.time() - t0:.0f}s", flush=True)
    print(f"{short} {name}: {k} new answers in {time.time() - t0:.0f}s" + (f" ({(time.time() - t0) / k:.2f}s each)" if k else ""), flush=True)


if __name__ == "__main__":
    main()
