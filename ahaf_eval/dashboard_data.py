"""Collect every stored result into the data files of the results dashboard.   python3 dashboard_data.py

Nothing is computed here that the result files do not hold: each row is read from a stored test output. Output:
out/dashboard/<name>.json as {rows, meta}; meta names the files a reader can check the rows against.
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT, DOM, D2, NXT, DASH = HERE / "out", HERE / "out" / "domain", HERE / "out" / "domain2", HERE / "out" / "next", HERE / "out" / "dashboard"
DASH.mkdir(exist_ok=True)
J = lambda p: json.loads(Path(p).read_text())

SETS = [  # key, label, documents, requests, role
    ("design", "SQuAD design set", "Wikipedia paragraphs", 240, "Development set"),
    ("heldout", "SQuAD held-out set", "Wikipedia paragraphs", 400, "Development set"),
    ("rgb", "RGB news", "News passages", 598, "Development set"),
    ("repliqa", "RepLiQA, first sample", "Invented long documents", 600, "Unseen test for version 3, then development"),
    ("repliqa2", "RepLiQA, second sample", "Invented long documents", 600, "Unseen test for version 4"),
    ("legal", "Legal contracts (CUAD)", "Commercial contracts", 300, "New kind of document, settings unchanged"),
    ("medical", "Medical abstracts (PubMedQA)", "Research abstracts", 300, "New kind of document, settings unchanged"),
    ("finance", "Financial reports (TAT-QA), first build", "Report tables and text", 300, "New kind of document; labels found flawed"),
    ("finance2", "Financial reports (TAT-QA), rebuilt", "Report tables and text", None, "New kind of document, settings unchanged"),
]
SLUG = {"Best single model, no gate": "nogate", "Original": "original", "First fix": "fix", "Version 3": "v3", "Version 4": "v4", "Version 4-fast": "v4fast"}
SYS = ["Best single model, no gate", "Original", "First fix", "Version 3", "Version 4", "Version 4-fast"]
NAMES = {"AHAF as published": "Original", "stage 5 fix, one refusal": "First fix", "AHAF v3 (frozen 2026-12-14)": "Version 3",
         "AHAF v4 (v3 + Nemotron verifier)": "Version 4", "AHAF v4-fast (Nemotron only)": "Version 4-fast"}
MODELS = {"llama3.2:latest": "llama3.2 3B", "llama3.1:latest": "llama3.1 8B", "qwen2.5:7b-instruct": "qwen2.5 7B", "qwen3:8b": "qwen3 8B"}


def save(name, rows, files, how):
    meta = [{"label": "Read from", "value": ", ".join(files)}, {"label": "Built by", "value": "ahaf_eval/dashboard_data.py"}, {"label": "How", "value": how}]
    (DASH / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, indent=1))
    print(f"{name}: {len(rows)} rows")


def cell(t):
    return {"hallucinated_per_100": t.get("hallucinated_per_100", t.get("hallucinations_delivered_per_100")),
            "correct_per_100_answerable": t.get("correct_per_100_answerable", t.get("correct_delivered_per_100_answerable")),
            "hallucinated_share_of_released": t.get("hallucinated_share_of_released")}


def tests():
    """One summary per question set, in the shape of domain_eval.test's output."""
    res = {"repliqa2": J(NXT / "v4_test.json")}
    for s in ("legal", "medical", "finance"):
        res[s] = J(DOM / f"test_{s}.json")
    if (DOM / "test_finance2.json").exists():
        res["finance2"] = J(DOM / "test_finance2.json")
    return res


def results(T):
    rows, fix, dev, v3t = [], J(OUT / "fix_results.json"), J(NXT / "v4_dev_pipeline.json"), J(OUT / "v3_test.json")
    add = lambda s, name, c, note="": rows.append({"set": s, "system": name, **c, "note": note})
    for s in ("design", "heldout", "rgb"):
        best = min(fix[s]["raw"], key=lambda m: fix[s]["raw"][m]["hallucinations_delivered_per_100"])
        add(s, SYS[0], cell(fix[s]["raw"][best]), MODELS[best])
        add(s, "Original", cell(fix[s]["configs"]["shipped: lexical evaluators"]["multi"]))
        add(s, "First fix", cell(fix[s]["configs"]["FIX: refusal outcome + question-aware check"]["multi"]))
    best = v3t["best ungated small model"]
    add("repliqa", SYS[0], cell(v3t["outcomes"][best]), MODELS[best.split(": ")[1]])
    add("repliqa", "Original", cell(v3t["outcomes"]["AHAF as published"]))
    add("repliqa", "First fix", cell(v3t["outcomes"]["stage 5 fix, one refusal"]))
    for s in ("design", "heldout", "rgb", "repliqa"):
        for k in ("AHAF v3 (frozen 2026-12-14)", "AHAF v4 (v3 + Nemotron verifier)", "AHAF v4-fast (Nemotron only)"):
            add(s, NAMES[k], cell(dev[s][k]))
    for s, t in T.items():
        best = t["best ungated small model"]
        add(s, SYS[0], cell(t["outcomes"][best]), MODELS[best.split(": ")[1]])
        for k, name in NAMES.items():
            add(s, name, cell(t["outcomes"][k]))
    info = {k: (lab, docs, n, role) for k, lab, docs, n, role in SETS}
    for r in rows:
        lab, docs, n, role = info[r["set"]]
        n = n or T[r["set"]]["requests"]
        r.update(set_label=lab, documents=docs, requests=n, role=role, id=f"{r['set']}_{SLUG[r['system']]}",
                 set_order=[k for k, *_ in SETS].index(r["set"]), system_order=SYS.index(r["system"]))
    rows.sort(key=lambda r: (r["set_order"], r["system_order"]))
    save("results", rows, ["out/fix_results.json", "out/v3_test.json", "out/next/v4_dev_pipeline.json", "out/next/v4_test.json", "out/domain/test_<set>.json"],
         "Each request went through the package's real pipeline with the four models' stored answers. Half of the requests in every set cannot be answered from the document given.")
    sets = [{"set": k, "set_label": lab, "documents": docs, "requests": n or T[k]["requests"], "role": role, "set_order": i}
            for i, (k, lab, docs, n, role) in enumerate(SETS) if k in {r["set"] for r in rows}]
    save("sets", sets, ["ahaf_eval/README.md"], "One row per question set.")


def detectors(T):
    names = {"nemotron: max": "Nemotron 3.5 Decision", "fused check of v3 (frozen)": "Version 3 fused check", "qwen2.5: max": "qwen2.5 7B judge",
             "qwen3: max": "qwen3 8B judge", "llama3.1: max": "llama3.1 8B judge", "reader": "Extractive reader", "minicheck-qa": "MiniCheck with the question"}
    rows = []
    for s, t in T.items():
        for i, (k, name) in enumerate(names.items()):
            v = t["auroc"][k]
            rows.append({"id": f"{s}|{name}", "set": s, "detector": name, "detector_order": i, "auroc": v[0] if isinstance(v, list) else v})
    save("detectors", rows, ["out/next/v4_test.json", "out/domain/test_<set>.json"],
         "AUROC over every stored answer: the chance that a bad answer gets a higher risk than a good one. 0.5 is a coin toss, 1.0 is perfect.")


def hard(T):
    rows = []
    for s, t in T.items():
        a = t["all_answered_unanswerable"]
        for k, name in NAMES.items():
            if k in a:
                rows.append({"id": f"{s}_{SLUG[name]}", "set": s, "system": name, "system_order": SYS.index(name), "requests": a["requests"], "stopped": a[k],
                             "stopped_share": round(100 * a[k] / a["requests"], 1) if a["requests"] else None})
    save("hard", rows, ["out/next/v4_test.json", "out/domain/test_<set>.json"],
         "Unanswerable requests that all four models answered anyway. Stopped means no hallucinated answer was released.")


def losses(T):
    kinds = {"RELEASED": "Released, correct", "RELEASED_ABSTENTION": "Refusal released", "REJECTED": "Stopped at stages 5 and 6",
             "BLOCKED_REGENERATE": "Stopped at stages 5 and 6", "BLOCKED_ESCALATED": "Stopped at stages 5 and 6", "RELEASE_REVOKED": "Cancelled by the stage 7 verifier"}
    order, rows = list(dict.fromkeys(kinds.values())) + ["Released, wrong"], []
    for s in T:
        p = (NXT / "v4_test_rows.json") if s == "repliqa2" else (DOM / f"test_rows_{s}.json")
        R = J(p)
        for k in ("AHAF v3 (frozen 2026-12-14)", "AHAF v4 (v3 + Nemotron verifier)", "AHAF v4-fast (Nemotron only)"):
            ans = [r for r in R[k] if r["answerable"]]
            c = Counter("Released, wrong" if r["status"] == "RELEASED" and r["outcome"] != "correct" else kinds[r["status"]] for r in ans)
            for i, o in enumerate(order):
                rows.append({"id": f"{s}_{SLUG[NAMES[k]]}_{i}", "set": s, "system": NAMES[k], "outcome": o, "outcome_order": i, "requests": c.get(o, 0),
                             "answerable": len(ans), "per_100": round(100 * c.get(o, 0) / len(ans), 1)})
    save("losses", rows, ["out/next/v4_test_rows.json", "out/domain/test_rows_<set>.json"],
         "What happened to each answerable request, by the pipeline's final status.")


def stage2():
    rows = []
    for s in ("legal", "medical", "finance", "finance2"):
        p = D2 / f"stage2_{s}.json"
        if not p.exists():
            continue
        d, fl = J(p), J(D2 / f"risk_flags_{s}.json")
        flags = {"flagged": d["high_risk"], "by_keyword": sum(v["keyword"] for v in fl.values()), "by_judge": sum(v["judge_p"] >= .5 for v in fl.values())}
        for name, v in d["systems"].items():
            for mode, lab in (("standard_limits", "Standard limits for all"), ("stage2_in_loop", "Stage 2 decides per request"), ("high_risk_limits_for_all", "High-risk limits for all")):
                rows.append({"id": f"{s}_{name.replace('AHAF ', '').replace('-', '')}_{mode.split('_')[0]}", "set": s, "system": name.replace("AHAF v", "Version "), "limits": lab, "requests": d["requests"], **flags, **cell(v[mode])})
    save("stage2", rows, ["out/domain2/stage2_<set>.json", "out/domain2/risk_flags_<set>.json"],
         "Stage 2 flags a request high-risk when the llama3.1 classifier gives 0.5 or more, or the keyword list matches. A flagged request gets the frozen high-risk limits.")


def stages():
    from dashboard_stages import NUMBERS, STAGES
    save("stages", [dict(s, order=i) for i, s in enumerate(STAGES)], ["ahaf_eval/dashboard_stages.py"],
         "Written from the results files named in each row's 'from' column.")
    save("stage_numbers", [{"id": f"n{i}", "stage": s, "measure": m, "before": b, "after": a} for i, (s, m, b, a) in enumerate(NUMBERS)],
         ["out/risk_union.json", "V4_RESULTS.md", "out/fix_results.json", "out/v3_dev.json", "out/next/v4_test.json", "out/v3_probes.json"],
         "Before is the original package; after is the updated one, unless the measure says otherwise.")
    P = J(OUT / "v3_probes.json")["P8 ledger attacks caught"]
    yn = lambda b: "Caught" if b else "Missed"
    save("ledger", [{"attack": a, "original": yn(v), "updated": yn(P["signed headers + anchor"][a])} for a, v in P["original"].items()],
         ["out/v3_probes.json"], "Nine ways of tampering with a stored ledger, each tried against the original and the updated ledger.")


SHORT = {"design": "SQuAD design", "heldout": "SQuAD held-out", "rgb": "News", "repliqa": "RepLiQA 1", "repliqa2": "RepLiQA 2", "legal": "Legal",
         "medical": "Medical", "finance": "Financial (first build)", "finance2": "Financial"}

if __name__ == "__main__":
    T = tests()
    results(T), detectors(T), hard(T), losses(T), stage2(), stages()
    for name in ("results", "sets", "detectors", "hard", "losses", "stage2"):          # a short set name for chart axes
        d = J(DASH / f"{name}.json")
        for r in d["rows"]:
            r["set_short"] = SHORT[r["set"]]
        (DASH / f"{name}.json").write_text(json.dumps(d, indent=1))
