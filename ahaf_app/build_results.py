"""Collect the outputs of the local re-run (ahaf_src/run_out) into data/results.json for the web app."""
import json, re, ast, sys, platform
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "ahaf_src" / "run_out"
WINLOG = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace") if len(sys.argv) > 1 else ""

def sim_rows(text):
    rows = []
    for l in text.splitlines():
        m = re.match(r"(independent detector misses|correlated detector misses|shared knowledge-base error)\s+(\d)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\w+)", l)
        if m:
            rows.append({"scenario": m[1], "n": int(m[2]), "released": float(m[3]), "wrong": float(m[4]),
                         "evals": int(m[5]), "ledger": m[6]})
    return rows

def replay_rows(text):
    rows = []
    for l in text.splitlines():
        m = re.match(r"(normal|fault) (full_only|static|adaptive) (\{.*\})$", l)
        if m:
            d = ast.literal_eval(re.sub(r"np\.float64\(([^)]*)\)", r"\1", m[3]))
            rows.append({"scenario": m[1], "policy": m[2], **d})
    return rows

def seed_rows(text):
    rows = []
    for l in text.splitlines():
        m = re.match(r"(\d) (static|adaptive) (\{.*?\}) (\[.*?\]) (\S+) (\S+)$", l)
        if m:
            d = ast.literal_eval(m[3])
            rows.append({"seed": int(m[1]), "policy": m[2], **d, "champions": ast.literal_eval(m[4]),
                         "delay_A_removed": None if m[5] == "None" else int(m[5]),
                         "delay_to_E": None if m[6] == "None" else int(m[6])})
    return rows

def section(log, k):
    parts = re.split(r"===== (\d)\. ", log)
    for i in range(1, len(parts) - 1, 2):
        if parts[i] == str(k):
            return parts[i + 1]
    return ""

local = {
    "sim": sim_rows((OUT / "3_simulate.txt").read_text()),
    "seeds": seed_rows((OUT / "4_selector_sim.txt").read_text()),
    "replay": replay_rows((OUT / "5_replay.txt").read_text()),
}
win = {"sim": sim_rows(section(WINLOG, 3)), "seeds": seed_rows(section(WINLOG, 4)),
       "replay": replay_rows(section(WINLOG, 5))}
sel = json.loads((OUT / "selector_sim_local.json").read_text())

# Fig. 14 traces (seed 0), same rolling windows as make_fig14.py, downsampled
def traces():
    A, S = np.load(OUT / "trace_adaptive.npz"), np.load(OUT / "trace_static.npz")
    y = A["y"]; T = len(y)
    def share(f, w=1000):
        c = np.cumsum(np.r_[0, f.astype(float)]); x = np.arange(w, T + 1); v = (c[w:] - c[:-w]) / w
        return [[int(a), round(float(b), 4)] for a, b in zip(x[::50], v[::50])]
    def resid(f, w=300):
        idx = np.nonzero(f)[0]; c = np.cumsum(np.r_[0, y[idx]])
        x, v = idx[w - 1:], (c[w:] - c[:-w]) / w
        st = max(1, len(x) // 400)
        return [[int(a), round(float(b), 4)] for a, b in zip(x[::st], v[::st])]
    ch, segs, s0 = A["champ"], [], 0
    for t in range(1, T + 1):
        if t == T or ch[t] != ch[s0]:
            segs.append([s0, t, str(ch[s0])]); s0 = t
    return {"T": T, "adaptive_share": share(A["fast"]), "static_share": share(S["fast"]),
            "adaptive_resid": resid(A["fast"]), "static_resid": resid(S["fast"]), "champion": segs}

res = {
    "machine": {"host": platform.node(), "os": f"{platform.system()} {platform.release()}",
                "python": platform.python_version(),
                "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                "cryptography": __import__("cryptography").__version__},
    "windows": {"host": "RAWAL", "os": "Windows", "python": "3.13.9", "numpy": "2.3.5", "scipy": "1.16.3",
                "cryptography": "46.0.3", "date": "Nov 25, 2026", "tests": "70 passed in 7.87s"},
    "local": local, "win": win,
    "match": {k: local[k] == win[k] for k in local},
    "selector_summary": sel["summary"], "oracle": sel["oracle_fast_share_by_phase"],
    "traces": traces(),
    "paper": {
        "table18": [["GPT-4", 9.3, 47.1, 2.4], ["GPT-3.5 Turbo", 10.2, 38.2, 1.2], ["Llama-2-70B-chat", 38.0, 20.4, 13.0],
                    ["Llama-2-13B-chat", 46.0, 12.0, 13.0], ["Llama-2-7B-chat", 50.2, 14.2, 28.1],
                    ["Mistral-7B-Instruct", 55.8, 23.3, 23.8], ["AHAF multi-agent, n = 6", 34.9, 58.0, 2.3]],
    },
}
(ROOT / "data" / "results.json").write_text(json.dumps(res))
print("match:", res["match"], "| rows:", {k: len(v) for k, v in local.items()}, "| win rows:", {k: len(v) for k, v in win.items()})
