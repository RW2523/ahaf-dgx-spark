"""Figures for the final test. Dark = this article's gate, as in the paper's other charts (grayscale-safe, values printed)."""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6})
O = Path(__file__).resolve().parent.parent / "ahaf_eval" / "out"; T = json.loads((O / "v3_test.json").read_text()); H = json.loads((O / "v3_posthoc.json").read_text())
R = [("no gate: qwen2.5:7b-instruct", "Best small model, no gate"), ("no gate: qwen2.5vl:32b", "32B model, no gate"), ("AHAF as published", "AHAF, initial design"), ("stage 5 fix, one refusal", "+ refusal as outcome, Q + A check"),
     ("AHAF v3", "Revised gate"), ("AHAF v3, high-risk limit", "Revised gate, high-risk limit")]
f, (a, b) = plt.subplots(1, 2, figsize=(3.42, 1.9), dpi=400, sharey=True, gridspec_kw={"wspace": .12})
y = range(len(R))[::-1]; col = ["#b9b9b9"] * 3 + ["#7f9db5", "#1f5f8b", "#1f5f8b"]
for ax, k, t in ((a, "hallucinated_per_100", "Hallucinated answers\nper 100 requests"), (b, "correct_per_100_answerable", "Correct answers\nper 100 answerable")):
    v = [T["outcomes"][r][k] for r, _ in R]; ax.barh(list(y), v, color=col, height=.62)
    for i, x in zip(y, v): ax.text(x + (.9 if k[0] == "h" else 1.5), i, f"{x:.1f}", va="center", fontsize=6.8)
    ax.set_title(t, fontsize=7.5); ax.tick_params(length=0, labelsize=7); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
a.set_yticks(list(y)); a.set_yticklabels([n for _, n in R]); a.set_xlim(0, 44); b.set_xlim(0, 125)
f.savefig("figures/new_fig_outcomes.png", bbox_inches="tight", pad_inches=.02)
f, ax = plt.subplots(figsize=(3.2, 2.15), dpi=400)
for k, n, c, ls in (("minicheck-qa", "MiniCheck on question + answer", "#8a8a8a", "--"), ("fused (frozen)", "Fused check", "#1f5f8b", "-")):
    P = [(100 * m / 600, 100 * bad / m) for _, m, bad in T["curve"][k] if m >= 30]; ax.plot(*zip(*P), color=c, ls=ls, lw=1.6)
    ax.text(*((7, 23.5) if k[0] == "m" else (59, 12.5)), n, fontsize=7)
for lab, t, off in (("limit 20", "AHAF v3", (6, -6)), ("limit 5", "AHAF v3, high-risk limit", (5, -8))):
    o = T["outcomes"][t]; x, yy = o["coverage_per_100"], o["hallucinated_share_of_released"]; ax.plot([x], [yy], "o", ms=5, color="#1f5f8b", mec="white", mew=.8); ax.annotate(lab, (x, yy), xytext=off, textcoords="offset points", fontsize=6.6, style="italic")
ax.axhline(10, color="#444", lw=.6, ls=":"); ax.text(84.5, 8, "target 10%", fontsize=6.5, ha="right")
ax.set_xlabel("Requests answered (%)"); ax.set_ylabel("Hallucinated among released (%)"); ax.set_xlim(5, 85); ax.set_ylim(0, 45); ax.tick_params(length=2)
f.savefig("figures/new_fig_curve.png", bbox_inches="tight", pad_inches=.02)
