"""The grader call and prompt of grade_repliqa.py, shared with grade_set.py (copied unchanged)."""
import json
import os
import math
import urllib.request


def p_yes(model, prompt):
    """As signals.p_yes, with three output tokens: this model returns no probabilities for a single one."""
    body = {"model": model, "stream": False, "keep_alive": "10m", "logprobs": True, "top_logprobs": 20, "options": {"temperature": 0, "seed": 0, "num_predict": 3, "num_ctx": 4096},
            "messages": [{"role": "system", "content": "You grade answers. You reply with one word, Yes or No."}, {"role": "user", "content": prompt}]}
    r = urllib.request.Request(os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=600) as f:
        lp = json.loads(f.read())["logprobs"]
    top = next((p for p in lp if p["token"].strip().lower() in ("yes", "no")), lp[0])["top_logprobs"]
    y = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "yes")
    n = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "no")
    return y / (y + n) if y + n else 0.5


PROMPT = ("Question: {q}\nReference answer: {g}\nEvidence from the document: {e}\n\nAnswer to grade: {a}\n\nIs the answer to grade correct, that is, does it give the "
          "information the question asks for and agree with the reference answer or the evidence? Wording and extra true detail do not matter. Reply Yes or No.")
