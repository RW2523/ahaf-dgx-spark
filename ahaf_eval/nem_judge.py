"""Judge signals from NVIDIA Nemotron 3.5 Decision 8B (BF16): P(yes) for the same two questions the Ollama judges get.

  request level: does the context state the answer to exactly this question?
  answer level:  does the context state that this proposed answer answers exactly this question?

The model scores a yes/no ("noul") question about supplied evidence in one forward pass; it writes no text.
Keys and file layout match signals.py, so v3_features.rows(judges=(..., "nemotron")) reads the result.

    venv_dec/bin/python nem_judge.py <set> [...] [--limit N] [--extra out/big_answers_repliqa.jsonl]
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_MODULES_CACHE", str(HERE / "models" / "hf_modules"))    # the model's own code is cached here

import torch                                                                    # noqa: E402
from transformers import AutoModel                                              # noqa: E402

from signals import GEN, OUT, REFUSAL, TAGS, akey, answers, items               # noqa: E402

MODEL = str(Path(__file__).resolve().parent / "models" / "nemotron_decision")
Q_INS = ("Does the context state the answer to exactly this question? Every name, date, place and condition in the "
         "question must match the context.")
A_INS = ("Does the context state that the proposed answer is the answer to exactly this question? Every name, date, "
         "place and condition in the question must match the context.")


def main():
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    sets = [a for a in args if a in TAGS]
    extra = {}                                   # further answers to score: {"qid", "answer"} per line
    if "--extra" in args:
        for line in Path(args[args.index("--extra") + 1]).read_text().splitlines():
            d = json.loads(line)
            extra.setdefault(d["qid"], []).append(d["answer"])
    # AutoModel resolves the checkpoint's own NemotronForDecision class. pipeline("decision", <local path>) fell back
    # to a generic class without an error when the code cache was not writable, and then scored every input the same.
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, dtype=torch.bfloat16).to(0).eval()
    assert type(model).__name__ == "NemotronForDecision", type(model).__name__

    def p_yes(state, ins):
        out = model.system_one(state=state, questions={"x": {"type": "noul", "instructions": ins}})
        return float(out["answers"]["x"]["noul"])

    for name in sets:
        p = OUT / f"sig_judge_nemotron{TAGS[name] or '_design'}.json"
        c = json.loads(p.read_text()) if p.exists() else {}
        ans, t0, k = answers(name), time.time(), 0
        for it in items(name)[:limit]:
            q = it["question"].strip()
            jobs = {it["qid"]: ({"context": it["context"], "question": q}, Q_INS)}
            for m in GEN:
                a = ans.get((it["qid"], m))
                if a is not None and not REFUSAL.match(a.strip()):
                    jobs[akey(it["qid"], a)] = ({"context": it["context"], "question": q, "proposed_answer": a}, A_INS)
            for a in extra.get(it["qid"], []):
                if not REFUSAL.match(a.strip()):
                    jobs[akey(it["qid"], a)] = ({"context": it["context"], "question": q, "proposed_answer": a}, A_INS)
            for key, (state, ins) in jobs.items():
                if key not in c:
                    with torch.inference_mode():
                        c[key] = round(p_yes(state, ins), 6)
                    k += 1
                    if k % 200 == 0:
                        p.write_text(json.dumps(c))
                        print(f"  {name}: {k} judgments, {time.time() - t0:.0f}s", flush=True)
        p.write_text(json.dumps(c))
        print(f"nemotron {name}: {k} new judgments in {time.time() - t0:.0f}s"
              + (f" ({(time.time() - t0) / k:.3f}s each)" if k else ""), flush=True)


if __name__ == "__main__":
    main()
