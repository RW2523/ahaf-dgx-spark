"""Do judges favour their own answers? AUROC and mean risk of each judge on answers from its own model and from the others, RepLiQA. -> out/v3_selfjudge.json"""
import json, numpy as np, v3_eval as V
from sklearn.metrics import roc_auc_score
T = V.rows("repliqa", judges=("llama3.1", "qwen2.5", "qwen3")); own = {"llama3.1": "llama3.1:latest", "qwen2.5": "qwen2.5:7b-instruct", "qwen3": "qwen3:8b"}; res = {}
for j, m in own.items():
    a, b = [r for r in T if r["model"] == m], [r for r in T if r["model"] != m]; k = f"judge-{j}"
    res[j] = {"auroc_own": round(roc_auc_score([r["y"] for r in a], [r[k] for r in a]), 3), "auroc_others": round(roc_auc_score([r["y"] for r in b], [r[k] for r in b]), 3),
              "mean_risk_bad_own": round(float(np.mean([r[k] for r in a if r["y"]])), 3), "mean_risk_bad_others": round(float(np.mean([r[k] for r in b if r["y"]])), 3)}
# the fused score on answers of the 32B model, which is neither judge nor generator in the gate
z = json.loads((V.OUT / "v3_frozen.json").read_text()); F = V.FusionModel(**z["fusion"])
a = [r for r in T if r["model"] == "llama3.2:latest"]; res["fused score, answers of llama3.2 (never a judge)"] = round(roc_auc_score([r["y"] for r in a], [V.prob(F, r) for r in a]), 3)
print(json.dumps(res, indent=1)); (V.OUT / "v3_selfjudge.json").write_text(json.dumps(res, indent=1))
