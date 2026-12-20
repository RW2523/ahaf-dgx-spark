"""Judge signals and MiniCheck pairs for the 32B model's RepLiQA answers (n = 1 behind the frozen gate)."""
import json
from signals import OUT, REFUSAL, A_PROMPT, akey, items, p_yes
from fix_eval import QA1
big = {json.loads(l)["qid"]: json.loads(l)["answer"] for l in (OUT / "big_answers_repliqa.jsonl").read_text().splitlines()}
its = [i for i in items("repliqa") if not REFUSAL.match(big[i["qid"]].strip())]
(OUT / "live_pairs_big_repliqa.jsonl").write_text("\n".join(json.dumps({"context": i["context"], "answer": QA1.format(question=i["question"].strip(), answer=big[i["qid"]])}) for i in its) + "\n")
for m in ("llama3.1:latest", "qwen2.5:7b-instruct", "qwen3:8b"):
    p = OUT / f"sig_judge_{m.split(':')[0]}_repliqa.json"; c = json.loads(p.read_text()); k = 0
    for i in its:
        key = akey(i["qid"], big[i["qid"]])
        if key not in c: c[key] = round(p_yes(m, A_PROMPT.format(c=i["context"], q=i["question"].strip(), a=big[i["qid"]])), 6); k += 1
    p.write_text(json.dumps(c)); print("judge", m, "32B answers:", k, flush=True)
