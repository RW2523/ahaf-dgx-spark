"""Write the dashboard's documents (page, script, settings, one per data file) as JSON files in docs/.
python3 build_docs.py            urls.json maps each data file to the address its upload returned."""
import json
import time
from pathlib import Path
H = Path(__file__).resolve().parent
DOCS = H / "docs"
DOCS.mkdir(exist_ok=True)
INFO = {
    "results": ("Results by question set and version", "Hallucinated and correct answers for each version of the gate on each question set."),
    "sets": ("Question sets", "The question sets used, with their size and their role in the tests."),
    "detectors": ("Detector quality", "How well each detector separates good answers from bad on each question set."),
    "hard": ("Hardest requests", "Unanswerable requests that all four models answered, and how many each version stopped."),
    "losses": ("Where answerable questions ended", "The final status of every answerable request, by version and question set."),
    "stage2": ("Stage 2 in the loop", "Results when the risk classifier chooses standard or high-risk limits for each request."),
    "stages": ("Stage-by-stage account", "What each pipeline stage did, what the tests found, what changed and why."),
    "stage_numbers": ("Before and after, by stage", "Key measures for each stage, for the original and the updated package."),
    "ledger": ("Ledger tampering attempts", "Nine attacks on a stored ledger and whether each ledger caught them."),
}
urls = json.loads((H / "urls.json").read_text()) if (H / "urls.json").exists() else {}
now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
now = now[:-2] + ":" + now[-2:]
w = lambda name, obj: (DOCS / f"{name}.json").write_text(json.dumps(obj))
w("meta", {"title": "AHAF results dashboard", "lang": "en"})
w("params", {"qset": "repliqa2", "metric": "hallucinated_per_100", "dmetric": "hallucinated_share_of_released", "lossys": "Version 4", "s2set": "medical", "stage": "5"})
w("file_index", {"text": (H / "index.html").read_text()})
w("file_app", {"text": (H / "app.js").read_text()})
for k, (title, desc) in INFO.items():
    if k in urls:
        w(f"dataset_{k}", {"title": title, "description": desc, "fixed": True, "updated": {"at": now, "by": "Claude"},
                           "source": {"kind": "file", "url": urls[k], "name": f"{k}.json", "format": "json"}})
print(sorted(p.name for p in DOCS.glob("*.json")), {p.name: p.stat().st_size for p in DOCS.glob("file_*.json")})
