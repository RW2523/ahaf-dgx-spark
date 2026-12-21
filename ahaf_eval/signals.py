"""Extra stage 5 / stage 7 signals for the fused check, cached per question set.

  reader   an extractive reader trained with unanswerable questions (deepset/deberta-v3-large-squad2). For each
           request: margin = best span score - "no answer" score (largest over passage windows), and the best span.
  judge    a local LLM asked one yes/no question; the signal is P(yes) from the token probabilities, not the word.
             request level: does the context state the answer to exactly this question?
             answer level:  does the context state that this proposed answer answers exactly this question?

    venv/bin/python signals.py reader <set> [...]
    python3 signals.py judge <model> <set> [...]
sets: design heldout rgb repliqa
"""
import hashlib
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TAGS = {"design": "", "heldout": "_heldout", "rgb": "_rgb", "repliqa": "_repliqa", "repliqa2": "_repliqa2",
        "legal": "_legal", "medical": "_medical", "finance": "_finance",     # domain sets (domain_prep.py), added 2026-12-20
        "finance2": "_finance2"}                                             # finance2_prep.py, added 2026-12-20
GEN = ["llama3.2:latest", "llama3.1:latest", "qwen2.5:7b-instruct", "qwen3:8b"]
REFUSAL = re.compile(r"^i cannot answer this from the context\.?$", re.I)


def items(name):
    return json.loads((OUT / f"live_items{TAGS[name]}.json").read_text())


def answers(name):
    a = {}
    for line in (OUT / f"live_answers{TAGS[name]}.jsonl").read_text().splitlines():
        d = json.loads(line)
        a[(d["qid"], d["model"])] = d["answer"]
    return a


def akey(qid, answer):
    return qid + "|" + hashlib.sha1(answer.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------------------------------- reader
def load_reader():
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer
    path = next((HERE / "models" / "models--deepset--deberta-v3-large-squad2" / "snapshots").iterdir())
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForQuestionAnswering.from_pretrained(path, torch_dtype=torch.float32).cuda().eval()

    def read(question, context, max_span=30):
        enc = tok(question, context, truncation="only_second", max_length=384, stride=128,
                  return_overflowing_tokens=True, return_offsets_mapping=True, padding=True, return_tensors="pt")
        off = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        with torch.no_grad():
            o = model(**{k: v.cuda() for k, v in enc.items()})
        best = None
        for w in range(len(off)):
            s, e = o.start_logits[w].float().cpu(), o.end_logits[w].float().cpu()
            ctx = torch.tensor([x == 1 for x in enc.sequence_ids(w)])
            null = float(s[0] + e[0])
            S = s.masked_fill(~ctx, -1e9)[:, None] + e.masked_fill(~ctx, -1e9)[None, :]
            S = S.masked_fill(~torch.ones_like(S, dtype=torch.bool).triu().tril(max_span - 1), -1e9)
            i = int(S.argmax())
            i, j = i // S.shape[1], i % S.shape[1]
            m = float(S[i, j]) - null
            if best is None or m > best["margin"]:
                best = {"margin": round(m, 4), "span": context[int(off[w][i][0]):int(off[w][j][1])].strip()}
        return best
    return read


def run_reader(sets):
    read = load_reader()
    for name in sets:
        p = OUT / f"sig_reader{TAGS[name] or '_design'}.json"
        c = json.loads(p.read_text()) if p.exists() else {}
        t0 = time.time()
        its = [i for i in items(name) if i["qid"] not in c]
        for it in its:
            c[it["qid"]] = read(it["question"], it["context"])
        p.write_text(json.dumps(c))
        print(f"reader {name}: {len(its)} requests in {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------------------------------- judge
SYS = "You check whether a context answers a question. You reply with one word, Yes or No."
Q_PROMPT = ("Context:\n{c}\n\nQuestion: {q}\n\nDoes the context state the answer to exactly this question? Every name, "
            "date, place and condition in the question must match the context. Reply Yes or No.")
A_PROMPT = ("Context:\n{c}\n\nQuestion: {q}\nProposed answer: {a}\n\nDoes the context state that the proposed answer is "
            "the answer to exactly this question? Every name, date, place and condition in the question must match the "
            "context. Reply Yes or No.")


def p_yes(model, prompt, num_ctx=4096):
    body = {"model": model, "stream": False, "keep_alive": "10m", "logprobs": True, "top_logprobs": 20,
            "options": {"temperature": 0, "seed": 0, "num_predict": 4 if model.startswith("qwen3") else 1, "num_ctx": num_ctx},
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}]}
    if model.startswith("qwen3"):
        body["think"] = False
    r = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f:
        d = json.loads(f.read())
    y = n = 0.0
    # qwen3 can emit an empty thinking block first: read the first position that holds a yes or a no
    pos = next((p for p in d["logprobs"] if p["token"].strip().lower() in ("yes", "no")), d["logprobs"][0])
    for t in pos["top_logprobs"]:
        w = t["token"].strip().lower()
        if w == "yes":
            y += math.exp(t["logprob"])
        elif w == "no":
            n += math.exp(t["logprob"])
    return y / (y + n) if y + n > 0 else 0.5


def run_judge(model, sets):
    short = model.split(":")[0]
    for name in sets:
        p = OUT / f"sig_judge_{short}{TAGS[name] or '_design'}.json"
        c = json.loads(p.read_text()) if p.exists() else {}
        ans, t0, k = answers(name), time.time(), 0
        for it in items(name):
            q = it["question"].strip()
            jobs = {it["qid"]: Q_PROMPT.format(c=it["context"], q=q)}
            for m in GEN:
                a = ans.get((it["qid"], m))
                if a is not None and not REFUSAL.match(a.strip()):
                    jobs[akey(it["qid"], a)] = A_PROMPT.format(c=it["context"], q=q, a=a)
            for key, prompt in jobs.items():
                if key not in c:
                    c[key] = round(p_yes(model, prompt), 6)
                    k += 1
            if k % 500 < 5:
                p.write_text(json.dumps(c))
        p.write_text(json.dumps(c))
        print(f"judge {short} {name}: {k} calls in {time.time() - t0:.0f}s", flush=True)
    urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", data=json.dumps(
        {"model": model, "keep_alive": 0}).encode(), headers={"Content-Type": "application/json"}), timeout=60).read()


if __name__ == "__main__":
    if sys.argv[1] == "reader":
        run_reader(sys.argv[2:])
    else:
        run_judge(sys.argv[2], sys.argv[3:])
