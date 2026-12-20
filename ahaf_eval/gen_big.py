"""Baseline: one larger local model (qwen2.5vl:32b, text only) answers the RepLiQA requests with the same prompt."""
import json, sys, time, urllib.request
import live_gen as g
g.NUM_CTX = 4096; M = "qwen2.5vl:32b"; P = g.HERE / "out" / "big_answers_repliqa.jsonl"
done = {json.loads(l)["qid"] for l in P.read_text().splitlines()} if P.exists() else set()
with open(P, "a") as f:
    for i, it in enumerate(json.loads((g.HERE / "out" / "live_items_repliqa.json").read_text())):
        if it["qid"] in done: continue
        t, dt = g.ask(M, it["context"], it["question"]); f.write(json.dumps({"qid": it["qid"], "model": M, "answer": t, "latency_s": round(dt, 3)}) + "\n"); f.flush()
        if i % 50 == 0: print(M, i, flush=True)
urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", data=json.dumps({"model": M, "keep_alive": 0}).encode(), headers={"Content-Type": "application/json"}), timeout=60).read()
print("big model done", flush=True)
