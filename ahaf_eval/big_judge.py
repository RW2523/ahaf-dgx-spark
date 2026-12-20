"""Judge signals from any Ollama model, for the judge comparison: P(yes) for the two questions of signals.py.

    python3 big_judge.py <ollama model> <short name> <set> [...] [--url http://localhost:11434] [--think] [--limit N]
                         [--extra answers.jsonl]

Output: out/sig_judge_<short name><tag>.json, same keys as signals.py. With --think the model reasons first and the
last Yes/No token it writes is read; without it the first Yes/No token among the first three is read.
"""
import json
import math
import sys
import time
import urllib.request

from signals import A_PROMPT, GEN, OUT, Q_PROMPT, REFUSAL, SYS, TAGS, akey, answers, items


def p_yes(url, model, prompt, think=False, num_ctx=4096):
    body = {"model": model, "stream": False, "keep_alive": "10m", "logprobs": True, "top_logprobs": 20,
            "options": {"temperature": 0, "seed": 0, "num_predict": 1500 if think else 3, "num_ctx": 8192 if think else num_ctx},
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}], "think": bool(think)}
    r = urllib.request.Request(url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=900) as f:
            d = json.loads(f.read())
    except urllib.error.HTTPError as e:                       # models without a thinking switch reject the field
        if "think" not in body:
            raise
        body.pop("think")
        r = urllib.request.Request(url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=900) as f:
            d = json.loads(f.read())
    lp = d.get("logprobs") or []
    hits = [p for p in lp if p["token"].strip().lower() in ("yes", "no")]
    if not hits:
        w = d["message"]["content"].strip().lower()
        return (1.0 if w.startswith("yes") else 0.0 if w.startswith("no") else 0.5), d
    pos = hits[-1] if think else hits[0]
    y = sum(math.exp(t["logprob"]) for t in pos["top_logprobs"] if t["token"].strip().lower() == "yes")
    n = sum(math.exp(t["logprob"]) for t in pos["top_logprobs"] if t["token"].strip().lower() == "no")
    return (y / (y + n) if y + n > 0 else 0.5), d


def main():
    a = sys.argv[1:]
    model, short = a[0], a[1]
    url = a[a.index("--url") + 1] if "--url" in a else "http://localhost:11434"
    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else None
    think = "--think" in a
    extra = {}                                   # further answers to judge: {"qid", "answer"} per line
    if "--extra" in a:
        for line in open(a[a.index("--extra") + 1]):
            d = json.loads(line)
            extra.setdefault(d["qid"], []).append(d["answer"])
    for name in [x for x in a[2:] if x in TAGS]:
        p = OUT / f"sig_judge_{short}{TAGS[name] or '_design'}.json"
        c = json.loads(p.read_text()) if p.exists() else {}
        ans, t0, k = answers(name), time.time(), 0
        for it in items(name)[:limit]:
            q = it["question"].strip()
            jobs = {it["qid"]: Q_PROMPT.format(c=it["context"], q=q)}
            for m in GEN:
                x = ans.get((it["qid"], m))
                if x is not None and not REFUSAL.match(x.strip()):
                    jobs[akey(it["qid"], x)] = A_PROMPT.format(c=it["context"], q=q, a=x)
            for x in extra.get(it["qid"], []):
                if not REFUSAL.match(x.strip()):
                    jobs[akey(it["qid"], x)] = A_PROMPT.format(c=it["context"], q=q, a=x)
            for key, prompt in jobs.items():
                if key not in c:
                    c[key] = round(p_yes(url, model, prompt, think)[0], 6)
                    k += 1
                    if k % 100 == 0:
                        p.write_text(json.dumps(c))
                        print(f"  {short} {name}: {k} judgments, {time.time() - t0:.0f}s", flush=True)
        p.write_text(json.dumps(c))
        print(f"{short} {name}: {k} new judgments in {time.time() - t0:.0f}s" + (f" ({(time.time() - t0) / k:.2f}s each)" if k else ""), flush=True)
    try:
        urllib.request.urlopen(urllib.request.Request(url + "/api/generate", data=json.dumps({"model": model, "keep_alive": 0}).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=60).read()
    except Exception:
        pass


if __name__ == "__main__":
    main()
