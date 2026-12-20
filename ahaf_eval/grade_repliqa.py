"""Grade answers to answerable RepLiQA questions against the annotators' answer. RepLiQA's reference answers are sentences,
so string match is too strict. A 32B local model that is not part of the gate gives P(correct) from the reference answer and
its evidence paragraph; every answer it calls wrong or is unsure about (P < 0.9) goes to a hand check.
    python3 grade_repliqa.py      -> out/repliqa_grades.json"""
import json, sys
from pathlib import Path
import math, urllib.request
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ahaf_v2" / "ahaf_multiagent"))
from ahaf import AbstentionDetector
from ahaf.agreement import informative
from signals import GEN, REFUSAL, akey, answers, items


def p_yes(model, prompt):
    """As signals.p_yes, with three output tokens: this model returns no probabilities for a single one."""
    body = {"model": model, "stream": False, "keep_alive": "10m", "logprobs": True, "top_logprobs": 20, "options": {"temperature": 0, "seed": 0, "num_predict": 3, "num_ctx": 4096},
            "messages": [{"role": "system", "content": "You grade answers. You reply with one word, Yes or No."}, {"role": "user", "content": prompt}]}
    r = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=600) as f:
        lp = json.loads(f.read())["logprobs"]
    top = next((p for p in lp if p["token"].strip().lower() in ("yes", "no")), lp[0])["top_logprobs"]
    y = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "yes")
    n = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower() == "no")
    return y / (y + n) if y + n else 0.5


HERE = Path(__file__).resolve().parent; P = HERE / "out" / "repliqa_grades.json"
PROMPT = ("Question: {q}\nReference answer: {g}\nEvidence from the document: {e}\n\nAnswer to grade: {a}\n\nIs the answer to grade correct, that is, does it give the "
          "information the question asks for and agree with the reference answer or the evidence? Wording and extra true detail do not matter. Reply Yes or No.")
REF = AbstentionDetector()
g = json.loads(P.read_text()) if P.exists() else {}
ans = answers("repliqa"); big = {}
bp = HERE / "out" / "big_answers_repliqa.jsonl"
if bp.exists(): big = {json.loads(l)["qid"]: json.loads(l)["answer"] for l in bp.read_text().splitlines()}
for it in items("repliqa"):
    if not it["answerable"]: continue
    for a in {ans[(it["qid"], m)] for m in GEN} | ({big[it["qid"]]} if it["qid"] in big else set()):
        k = akey(it["qid"], a)
        if k in g or REFUSAL.match(a.strip()): continue
        if REF.is_abstention(a): continue
        wg, ng = informative(it["gold"][0], it["question"]); wa, na = informative(a, it["question"])
        if (wg or ng) and ng <= na and (len(wg & wa) / len(wg) if wg else 1) >= 0.75:
            g[k] = 2.0; continue                              # clear match by words and numbers: no model needed
        g[k] = round(p_yes("qwen2.5vl:32b", PROMPT.format(q=it["question"], g=it["gold"][0], e=it["evidence"], a=a)), 4)
    P.write_text(json.dumps(g))
import urllib.request
urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", data=json.dumps({"model": "qwen2.5vl:32b", "keep_alive": 0}).encode(), headers={"Content-Type": "application/json"}), timeout=60).read()
print("judge grading done", len(g))
