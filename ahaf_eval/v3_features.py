"""Features and labels for the fused check: one row per (request, model) whose answer is not a refusal."""
import importlib.util, json, math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
sys.path.insert(0, str(HERE))
import fix_eval as fe                                   # noqa: E402  (QSet, grading, MiniCheck cache)
from signals import TAGS, akey                          # noqa: E402
from ahaf import AbstentionDetector, SameMeaning        # noqa: E402
from ahaf.agreement import disagree_shares              # noqa: E402
fe.TAGS["repliqa"] = "_repliqa"
MODELS, le = fe.MODELS, fe.le
DET, SAME = AbstentionDetector(), SameMeaning()


def sig(name, kind):
    p = HERE / "out" / f"sig_{kind}{TAGS[name] or '_design'}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def reader_risk(margin):
    return 1 / (1 + math.exp(max(-30.0, min(30.0, margin))))       # P(no answer) against the best span


def rows(name, judges=("llama3.1", "qwen2.5"), labels=True):
    qs = fe.QSet(name)
    rd, jd = sig(name, "reader"), {j: sig(name, f"judge_{j}") for j in judges}
    out = []
    for it in qs.items:
        ans = {m: qs.ans[(it["qid"], m)] for m in MODELS}
        refused = [m for m in MODELS if DET.is_abstention(ans[m])]
        cand = {m: a for m, a in ans.items() if m not in refused}
        dis = disagree_shares(cand, it["question"], SAME)
        for m, a in cand.items():
            st = qs.statements(it, m)
            r = {"set": name, "qid": it["qid"], "model": m, "answerable": it["answerable"], "answer": a,
                 "minicheck-qa": qs.mc.get(le.key(it["context"], st["qa1"])),
                 "minicheck-qa2": qs.mc.get(le.key(it["context"], st["qa2"])),
                 "reader": reader_risk(rd[it["qid"]]["margin"]) if it["qid"] in rd else None,
                 "refused_share": len(refused) / len(MODELS), "disagree_share": dis[m]}
            for j in judges:
                q, x = jd[j].get(it["qid"]), jd[j].get(akey(it["qid"], a))
                r[f"judge-{j}-q"] = None if q is None else 1 - q
                r[f"judge-{j}"] = None if x is None else 1 - x
            if labels:
                r["y"] = int(qs.grade(it, a) in ("wrong", "invented"))
            out.append(r)
    return out


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    for s in sys.argv[1:] or ("design", "heldout", "rgb"):
        R = rows(s)
        print(s, len(R), "answers, bad", sum(r["y"] for r in R))
        for k in [k for k in R[0] if k.startswith(("mini", "reader", "judge", "refused", "disagree"))]:
            v = [(r["y"], r[k]) for r in R if r[k] is not None]
            na = [(r["y"], r[k]) for r in R if r[k] is not None and r["refused_share"] == 0]
            if len(v) > 0.95 * len(R):
                print(f"   {k:20s} all {roc_auc_score(*zip(*v)):.3f}   no model refused {roc_auc_score(*zip(*na)) if len({a for a, _ in na}) > 1 else float('nan'):.3f}  (bad {sum(a for a, _ in na)}/{len(na)})")
