"""Build the static site (../ahaf_site): the same page, with the Python code zipped for Pyodide in the browser."""
import json, shutil, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent / "ahaf_src" / "ahaf_multiagent"
SITE = ROOT.parent / "ahaf_site"
shutil.rmtree(SITE, ignore_errors=True)
SITE.mkdir()
for f in ("index.html", "worker.js"):
    shutil.copy(ROOT / "static" / f, SITE / f)
res = json.loads((ROOT / "data" / "results.json").read_text())
res["machine"].pop("host", None)
with zipfile.ZipFile(SITE / "py.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT / "core.py", "core.py")
    z.writestr("data/results.json", json.dumps(res))
    z.write(PKG / "simulate.py", "ahaf_multiagent/simulate.py")
    for d in ("ahaf", "tests"):
        for f in sorted((PKG / d).glob("*.py")):
            z.write(f, f"ahaf_multiagent/{d}/{f.name}")
(SITE / "_headers").write_text("/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: no-referrer\n")
print("built", SITE, {f.name: f.stat().st_size for f in SITE.iterdir()})
