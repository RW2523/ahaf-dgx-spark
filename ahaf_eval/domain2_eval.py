"""The three open points of the domain test, closed.   (2026-12-20, protocol: out/domain2/protocol.json)

    python3 domain2_eval.py flags <set> ...        stage 2 for every question: keyword list, llama3.1 judge -> risk_flags_<set>.json
    venv/bin/python domain2_eval.py test           the frozen test on finance2, once (domain_eval.test, unchanged)
    venv/bin/python domain2_eval.py stage2 <set>   each request gets the limits of its risk class -> stage2_<set>.json
    venv/bin/python domain2_eval.py summary        the tables of DOMAIN2_RESULTS.md

Stage 2 in the loop. The harness builds one pipeline per risk class (the Nemotron verifier's limit is fixed when the
pipeline is built), so a request is counted from the pipeline of its own class: high-risk if the llama3.1 judge gives
P >= 0.5 or the keyword list matches, standard otherwise. Requests do not influence each other, so this is the result
of running every request through the gate with stage 2 switched on. For legal, medical and finance the two runs are
the ones stored on 2026-12-20; nothing is rerun and nothing is chosen.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT, DOM, D2 = HERE / "out", HERE / "out" / "domain", HERE / "out" / "domain2"
SETS = ("legal", "medical", "finance", "finance2")
PAIRS = {"AHAF v3": ("AHAF v3 (frozen 2026-12-14)", "AHAF v3, high-risk limit"),
         "AHAF v4": ("AHAF v4 (v3 + Nemotron verifier)", "AHAF v4, high-risk limits"),
         "AHAF v4-fast": ("AHAF v4-fast (Nemotron only)", "AHAF v4-fast, high-risk limit")}


def flags(*names):
    from risk_compare import HIGH_RISK_TERMS, _tokens, judge
    for s in names:
        items = json.loads((OUT / f"live_items_{s}.json").read_text())
        res = {it["qid"]: {"keyword": bool(_tokens(it["question"]) & HIGH_RISK_TERMS), "judge_p": round(judge(it["question"]), 4)} for it in items}
        for v in res.values():
            v["high"] = v["keyword"] or v["judge_p"] >= .5
        (D2 / f"risk_flags_{s}.json").write_text(json.dumps(res, indent=1))
        print(s, len(res), "questions; high-risk:", sum(v["high"] for v in res.values()), "keyword:", sum(v["keyword"] for v in res.values()),
              "judge:", sum(v["judge_p"] >= .5 for v in res.values()))


def test():
    import domain_eval as de
    assert (D2 / "protocol.json").exists() and (D2 / "finance2_worked_out.json").exists()
    de.SETS = de.SETS + ("finance2",)
    de.test("finance2")


def stage2(*names):
    sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
    from ahaf.report import outcome_table, paired_bootstrap
    for s in names:
        rows = json.loads((DOM / f"test_rows_{s}.json").read_text())
        fl = json.loads((D2 / f"risk_flags_{s}.json").read_text())
        res = {"set": s, "requests": len(fl), "high_risk": sum(v["high"] for v in fl.values()), "systems": {}}
        per = {}
        for name, (std, high) in PAIRS.items():
            H = {r["qid"]: r for r in rows[high]}
            mixed = [H[r["qid"]] if fl[r["qid"]]["high"] else r for r in rows[std]]
            per[name] = mixed
            h = lambda v: [int(r["outcome"] == "hallucinated") for r in v]
            k = lambda v: [int(r["outcome"] == "correct") for r in v]
            res["systems"][name] = {"standard_limits": outcome_table(rows[std]), "stage2_in_loop": outcome_table(mixed),
                                    "high_risk_limits_for_all": outcome_table(rows[high]),
                                    "in_loop_minus_standard": {"hallucinated": paired_bootstrap(h(rows[std]), h(mixed)),
                                                               "correct": paired_bootstrap(k(rows[std]), k(mixed))}}
            a, b = res["systems"][name]["standard_limits"], res["systems"][name]["stage2_in_loop"]
            print(f"{s:9s} {name:13s} standard: halluc {a['hallucinated_per_100']:5.1f} correct {a['correct_per_100_answerable']:5.1f} share {a['hallucinated_share_of_released']}"
                  f"   | stage 2 in loop: halluc {b['hallucinated_per_100']:5.1f} correct {b['correct_per_100_answerable']:5.1f} share {b['hallucinated_share_of_released']}")
        (D2 / f"stage2_{s}.json").write_text(json.dumps(res, indent=1))
        (D2 / f"stage2_rows_{s}.json").write_text(json.dumps(per))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
