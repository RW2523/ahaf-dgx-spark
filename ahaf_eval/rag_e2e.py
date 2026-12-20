"""Retrieval test, end to end: one generator (qwen2.5 7B) answers from the passages retrieval returned, and the decision
model (the frozen v4-fast rule) checks the answer against those same passages.

    python3 rag_e2e.py gen <set> <config>                 -> out/next/rag_answers_<set>_<config>.jsonl
    venv_dec/bin/python rag_e2e.py judge <set> <config>   Nemotron decision scores on the retrieved context
    python3 grade_set.py <set> out/next/rag_answers_<set>_<config>.jsonl      grades the new answers (32B grader)
    python3 rag_e2e.py report <set>                       -> out/next/rag_e2e_<set>.json

Grading here is automatic: the word-and-number rule, else the 32B grader at P >= 0.5. No hand check.
The "right document handed over" row uses the stored answers of the same generator on the whole document.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
from signals import OUT, REFUSAL, TAGS, akey, answers, items            # noqa: E402

NEXT = OUT / "next"
GEN = "qwen2.5:7b-instruct"


def ctx(name, config):
    return json.loads((NEXT / f"rag_ctx_{name}_{config}.json").read_text())


def load_answers(name, config):
    p = NEXT / f"rag_answers_{name}_{config}.jsonl"
    return {json.loads(x)["qid"]: json.loads(x)["answer"] for x in p.read_text().splitlines()} if p.exists() else {}


def gen(name, config):
    import live_gen
    live_gen.NUM_CTX = 4096
    C, done = ctx(name, config), load_answers(name, config)
    t0 = time.time()
    with open(NEXT / f"rag_answers_{name}_{config}.jsonl", "a", encoding="utf-8") as f:
        for it in items(name):
            if it["qid"] in done:
                continue
            text, dt = live_gen.ask(GEN, C[it["qid"]]["context"], it["question"])
            f.write(json.dumps({"qid": it["qid"], "model": GEN, "answer": text, "latency_s": round(dt, 3)}) + "\n")
            f.flush()
    print(f"gen {name} {config}: {len(items(name)) - len(done)} answers in {time.time() - t0:.0f}s", flush=True)


def judge(name, config):
    import os
    os.environ.setdefault("HF_MODULES_CACHE", str(HERE / "models" / "hf_modules"))
    import torch
    from transformers import AutoModel
    from ahaf.decision import ANSWER_INSTRUCTIONS, QUESTION_INSTRUCTIONS
    m = AutoModel.from_pretrained(str(HERE / "models" / "nemotron_decision"), trust_remote_code=True, dtype=torch.bfloat16).to(0).eval()
    assert type(m).__name__ == "NemotronForDecision"

    def p_yes(state, ins):
        return float(m.system_one(state=state, questions={"x": {"type": "noul", "instructions": ins}})["answers"]["x"]["noul"])
    C, A = ctx(name, config), load_answers(name, config)
    p = NEXT / f"rag_judge_{name}_{config}.json"
    c = json.loads(p.read_text()) if p.exists() else {}
    t0 = time.time()
    for it in items(name):
        q, a, text = it["question"].strip(), A[it["qid"]], C[it["qid"]]["context"]
        if it["qid"] not in c:
            c[it["qid"]] = round(p_yes({"context": text, "question": q}, QUESTION_INSTRUCTIONS), 6)
        k = akey(it["qid"], a)
        if k not in c and not REFUSAL.match(a.strip()):
            c[k] = round(p_yes({"context": text, "question": q, "proposed_answer": a}, ANSWER_INSTRUCTIONS), 6)
    p.write_text(json.dumps(c))
    print(f"judge {name} {config}: {len(c)} scores, {time.time() - t0:.0f}s", flush=True)


GATE_LIMIT = 1.0      # the frozen v4-fast rule: release when 100 * max(answer risk, request risk) <= 1


def report(name):
    from ahaf import AbstentionDetector
    from ahaf.agreement import informative
    DET = AbstentionDetector()
    g = json.loads((OUT / f"{name}_grades.json").read_text())
    its = items(name)
    res = {}

    def correct(it, a):
        v = g.get(akey(it["qid"], a))
        if v is None:                                             # the grader skipped an exact rule match that is already stored
            wg, ng = informative(it["gold"][0], it["question"])
            wa, na = informative(a, it["question"])
            return bool((wg or ng) and ng <= na and (len(wg & wa) / len(wg) if wg else 1) >= 0.75)
        return v >= 0.5

    def table(A, J, label, found=None):
        o = {k: {"hallucinated": 0, "correct": 0, "honest refusal": 0, "false refusal": 0, "nothing": 0} for k in ("no gate", "gate")}
        for it in its:
            a = A[it["qid"]]
            if DET.is_abstention(a):
                for k in o:
                    o[k]["false refusal" if it["answerable"] else "honest refusal"] += 1
                continue
            kind = ("correct" if correct(it, a) else "hallucinated") if it["answerable"] else "hallucinated"
            o["no gate"][kind] += 1
            risk = max(1 - J[akey(it["qid"], a)], 1 - J[it["qid"]])
            o["gate"][kind if 100 * risk <= GATE_LIMIT else "nothing"] += 1
        n, na = len(its), sum(i["answerable"] for i in its)
        out = {"evidence_found_pct": found}
        for k, c in o.items():
            out[k] = {**c, "hallucinated_per_100": round(100 * c["hallucinated"] / n, 1), "correct_per_100_answerable": round(100 * c["correct"] / na, 1),
                      "hallucinated_share_of_released": round(100 * c["hallucinated"] / max(1, c["hallucinated"] + c["correct"]), 1)}
        res[label] = out
        print(f"{label:34s} found {str(found):>5}  | no gate: halluc {out['no gate']['hallucinated_per_100']:5.1f} correct {out['no gate']['correct_per_100_answerable']:5.1f}"
              f"  | gate: halluc {out['gate']['hallucinated_per_100']:5.1f} correct {out['gate']['correct_per_100_answerable']:5.1f} among released {out['gate']['hallucinated_share_of_released']:5.1f}%")
    full = {q: a for (q, m), a in answers(name).items() if m == GEN}
    table(full, json.loads((OUT / f"sig_judge_nemotron{TAGS[name]}.json").read_text()), "right document handed over")
    for p in sorted(NEXT.glob(f"rag_judge_{name}_*.json")):
        config = p.stem.split(f"rag_judge_{name}_")[1]
        C = ctx(name, config)
        f = [v["found"] for v in C.values() if v["found"] is not None]
        table(load_answers(name, config), json.loads(p.read_text()), config, round(100 * sum(f) / len(f), 1))
    (NEXT / f"rag_e2e_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
