import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"] = "Liberation Serif"
f, ax = plt.subplots(figsize=(3.42, 4.75), dpi=400); ax.set_xlim(0, 100); ax.set_ylim(0, 139); ax.axis("off")
def box(x, y, w, h, t, s=None, dark=False, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.3", fc="#dedede" if dark else "#f6f6f6", ec="#222", lw=.7))
    if s: ax.text(x + w/2, y + h*.66, t, ha="center", va="center", fontsize=fs, weight="bold"); ax.text(x + w/2, y + h*.29, s, ha="center", va="center", fontsize=fs-1.5)
    else: ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=fs)
def arr(x0, y0, x1, y1, t=None, dx=1.5, ha="left"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.7, color="#222", mutation_scale=6, shrinkA=0, shrinkB=0))
    if t: ax.text((x0+x1)/2+dx, (y0+y1)/2, t, fontsize=5.6, style="italic", va="center", ha=ha)
box(14, 128, 72, 10, "Question and one grounded context", "stages 1 to 3; risk class from a classifier")
for k in range(4): box(4 + 24*k, 112, 20, 8, f"Model {k+1}"); arr(50 if k in (1,2) else 14+24*k, 128, 14+24*k, 120) if k in (1,2) else arr(20 if k==0 else 80, 128, 14+24*k, 120)
box(4, 96, 40, 9, "Answers", "compared by meaning"); box(56, 96, 40, 9, "Refusals", "recorded, never scored")
for k in range(4): arr(14+24*k, 112, 24 if k < 2 else (30 if k==2 else 38), 105)
arr(90, 112, 76, 105); arr(66, 112, 70, 105)
for k, n in enumerate(["MiniCheck on\nQ + A", "Extractive\nreader", "LLM judge A\nP(yes)", "LLM judge B\nP(yes)"]): box(4 + 24*k, 78, 20, 10.5, n, dark=True, fs=5.9); arr(24, 96, 14+24*k, 88.5)
box(14, 61, 72, 10, "Fused probability p", "equal weight per detector, then calibrated", dark=True)
for k in range(4): arr(14+24*k, 78, 26+16*k, 71)
ax.plot([96, 98.5, 98.5], [100.5, 100.5, 33.5], color="#222", lw=.7); arr(98.5, 33.5, 96, 33.5); ax.text(97.3, 52, "majority refuse", fontsize=5.6, style="italic", rotation=90, ha="right", va="center")
box(14, 45, 72, 9, "p ≤ limit for the risk class?", "limit set on labeled data"); arr(50, 61, 50, 54)
box(4, 29, 43, 9, "Most reliable model", "its passing answer is forwarded"); box(57, 29, 39, 9, "Refuse or withhold", "fixed message")
arr(32, 45, 26, 38, "some pass", -2, "right"); arr(68, 45, 76, 38, "none passes")
box(4, 15, 43, 9, "Approvers, then verifiers", "verifier family not used in stage 5"); arr(25.5, 29, 25.5, 24)
arr(47, 19.5, 76, 29, "rejected", 3)
box(4, 1, 92, 9, "Ledger: every block signed over its full header", "head hash published to an external anchor", dark=True); arr(25.5, 15, 25.5, 10); arr(86, 29, 86, 10)
f.savefig("figures/new_fig_gate.png", bbox_inches="tight", pad_inches=.02)
