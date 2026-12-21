"""Build the stand-alone site in ../docs (served by GitHub Pages).   python3 ahaf_dashboard/build_site.py

Written by this script:  docs/index.html, docs/app.js, docs/data/<the nine result files>.json
Kept by hand, never overwritten:  docs/data/architecture.json (the flow drawing), docs/data/extras.json,
                                  docs/runtime.js, docs/flow.js, docs/extras.js, docs/EDITING.md, docs/vendor/
The page text and charts come from index.html and app.js in this folder, so the site and the Claude artifact
show the same results. Run ahaf_eval/dashboard_data.py first when a result file has changed."""
import re
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parent
DOCS = ROOT / "docs"
DATA = ROOT / "ahaf_eval" / "out" / "dashboard"
REPO = "https://github.com/RW2523/ahaf-dgx-spark"

SHELL_CSS = """
:root { --color-fg:#191919; --color-fg-muted:#666666; --color-bg:#f9f9f9; --color-panel:#ffffff; --color-border-line:#e2e2e2;
  --color-ok:#006c10; --color-warn:#9a5b00; --color-bad:#c62f30; --cds-chart-muted:#b0b0b0; --cds-chart-status-critical:#dc3c3d;
  --fl-line:#8a8a8a; --fl-changed:#257de0; --fl-changed-bg:#eaf3fe; --fl-changed-ink:#1757ac; --fl-new:#00a888; --fl-new-bg:#e3f7f2; --fl-new-ink:#00705a;
  --font-anthropic-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-anthropic-serif: "Iowan Old Style", "Palatino Linotype", Georgia, serif; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { DARK } }
:root[data-theme="dark"] { DARK }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--color-bg); color: var(--color-fg); font-family: var(--font-anthropic-sans); }
.site-bar { display: flex; flex-wrap: wrap; gap: 8px 16px; justify-content: space-between; align-items: center; max-width: 1180px; margin: 0 auto; padding: 14px 24px 0; font-size: 13px; color: var(--color-fg-muted); }
.site-bar a, .site-foot a, .ah a { color: inherit; text-underline-offset: 2px; }
.site-bar span { display: inline-flex; gap: 12px; align-items: center; flex-wrap: wrap; }
#dash-root { max-width: 1180px; margin: 0 auto; padding: 20px 24px 40px; box-sizing: border-box; }
.site-foot { max-width: 1180px; margin: 0 auto; padding: 0 24px 48px; font-size: 13px; color: var(--color-fg-muted); display: flex; flex-direction: column; gap: 6px; }
.dash-select { font: inherit; padding: 6px 10px; border: 1px solid var(--color-border-line); border-radius: 8px; background-color: var(--color-panel); color: var(--color-fg); }
.ah-stack { display: flex; flex-direction: column; gap: 24px; }
.ah-step:disabled { opacity: .45; cursor: default; }
a.ah-step { text-decoration: none; }
.fl-ctl { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.fl-summary { display: flex; flex-direction: column; gap: 12px; }
.fl-stat { display: flex; flex-direction: column; gap: 4px; border-left: 3px solid var(--color-border-line); padding-left: 12px; }
.fl-scroll { overflow-x: auto; padding: 4px 2px 8px; }
.fl-holder { position: relative; }
.fl-canvas { position: relative; transform-origin: top left; }
.fl-canvas svg { position: absolute; left: 0; top: 0; overflow: visible; }
.fl-edge { fill: none; stroke: var(--fl-line); stroke-width: 1.6; }
.fl-edge-new { stroke: var(--fl-new); stroke-width: 2.4; }
.fl-edge-gone { stroke-dasharray: 4 4; opacity: .6; }
.fl-head { fill: var(--fl-line); } .fl-head-new { fill: var(--fl-new); }
.fl-elabel { font-size: 11.5px; font-family: var(--font-anthropic-sans); fill: var(--color-fg-muted); paint-order: stroke; stroke: var(--color-panel); stroke-width: 5px; stroke-linejoin: round; }
.fl-elabel-new { fill: var(--fl-new-ink); font-weight: 600; }
.fl-node { position: absolute; box-sizing: border-box; text-align: left; font: inherit; color: var(--color-fg); background: var(--color-bg); border: 1.5px solid var(--color-border-line); border-radius: 10px; padding: 9px 12px; display: flex; flex-direction: column; gap: 3px; cursor: pointer; overflow: hidden; }
.fl-node:hover { border-color: var(--color-fg-muted); }
.fl-node:focus-visible { outline: 2px solid var(--color-fg); outline-offset: 2px; }
.fl-node[aria-pressed="true"] { box-shadow: 0 0 0 2.5px var(--color-fg); }
.fl-node[data-status="changed"] { border-color: var(--fl-changed); background: var(--fl-changed-bg); }
.fl-node[data-status="new"] { border-color: var(--fl-new); background: var(--fl-new-bg); }
.fl-node[data-status="off"], .fl-node[data-status="switched-off"], .fl-node[data-status="absent"] { border-style: dashed; border-color: var(--fl-line); background: transparent; }
.fl-top { display: flex; justify-content: space-between; gap: 6px; align-items: center; min-height: 17px; }
.fl-stage { font-size: 11px; color: var(--color-fg-muted); }
.fl-tag { font-size: 10.5px; border-radius: 999px; padding: 0 7px; border: 1px solid currentColor; color: var(--color-fg-muted); white-space: nowrap; }
.fl-node[data-status="changed"] .fl-tag { color: var(--fl-changed-ink); } .fl-node[data-status="new"] .fl-tag { color: var(--fl-new-ink); }
.fl-title { font-weight: 600; font-size: 13.5px; line-height: 1.2; }
.fl-label { font-size: 12.5px; line-height: 1.25; color: var(--color-fg-muted); }
.fl-key { width: 16px; height: 11px; border-radius: 3px; border: 1.5px solid var(--color-border-line); background: var(--color-bg); display: inline-block; }
.fl-key.k-changed { border-color: var(--fl-changed); background: var(--fl-changed-bg); } .fl-key.k-new { border-color: var(--fl-new); background: var(--fl-new-bg); }
.fl-key.k-off { border-style: dashed; border-color: var(--fl-line); background: transparent; } .fl-key.k-edge { height: 0; border: 0; border-top: 2.4px solid var(--fl-new); border-radius: 0; }
.fl-detail { display: flex; flex-direction: column; gap: 12px; }
.fl-vars { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px; }
.fl-var { border: 1px solid var(--color-border-line); border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 6px; background: var(--color-bg); font-size: 14px; }
.fl-var[data-current] { border-color: var(--color-fg); background: var(--color-panel); }
.fl-var-head { display: flex; flex-direction: column; gap: 2px; }
.fl-var-in { font-size: 12px; color: var(--color-fg-muted); }
.fl-k { font-weight: 600; }
.fl-link { font: inherit; color: inherit; background: none; border: 0; padding: 0; text-decoration: underline; text-underline-offset: 2px; cursor: pointer; }
.fl-edit summary { cursor: pointer; font-size: 18px; font-weight: 500; }
.fl-edit[open] summary { margin-bottom: 6px; }
#fl-json { width: 100%; min-height: 340px; box-sizing: border-box; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; line-height: 1.45; color: var(--color-fg); background: var(--color-bg); border: 1px solid var(--color-border-line); border-radius: 8px; padding: 10px; resize: vertical; tab-size: 2; }
.fl-bad { color: var(--color-bad) !important; }
.ah code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .92em; }
"""
DARK = ("--color-fg:#efefef; --color-fg-muted:#9c9c9c; --color-bg:#0b0b0b; --color-panel:#191919; --color-border-line:#303030; "
        "--color-ok:#53c556; --color-warn:#e0a458; --color-bad:#eb6263; --cds-chart-muted:#5c5c5c; --cds-chart-status-critical:#dc3c3d; "
        "--fl-line:#7a7a7a; --fl-changed:#338ced; --fl-changed-bg:#10233a; --fl-changed-ink:#84b9f3; --fl-new:#00a888; --fl-new-bg:#0c2b26; --fl-new-ink:#5fd3bd; color-scheme: dark;")

ARCH = """
  <section class="ah-page" id="architecture" hidden>
    <p>AHAF sends each request through eight stages. This drawing shows the flow for one version at a time and marks what differs from the version you compare it with. Pick a step to read what it does, how it changed and what the change did.</p>
    <div class="ah-card" id="flow-pick">
      <div class="ah-controls">
        <div class="fl-ctl"><span class="ah-muted">Version shown</span><div class="ah-steps" data-draw="flow-versions" role="group" aria-label="Version shown"></div></div>
        <label>Compare with <select class="dash-select" id="flow-base" data-draw="flow-base" aria-label="Compare with"></select></label>
      </div>
      <div data-draw="flow-summary"></div>
    </div>
    <div class="ah-card" id="flow-card">
      <h2>The flow of one request</h2>
      <div class="ah-legend" aria-hidden="true">
        <span><i class="fl-key"></i>Same as the compared version</span>
        <span><i class="fl-key k-changed"></i>Changed</span>
        <span><i class="fl-key k-new"></i>New</span>
        <span><i class="fl-key k-off"></i>Off, or not in this version</span>
        <span><i class="fl-key k-edge"></i>New connection</span>
      </div>
      <div class="fl-scroll" data-draw="flow"></div>
      <p class="ah-muted">An arrow shows what one stage passes to the next. Every stage also writes a record to the ledger. Each box carries a word tag as well as a colour, so the drawing reads without colour.</p>
    </div>
    <div class="ah-card" id="flow-detail" data-draw="flow-detail"></div>
    <div class="ah-card" id="flow-changes" data-draw="flow-changes"></div>
    <details class="ah-card fl-edit" id="flow-edit">
      <summary>Change this drawing</summary>
      <p>The whole drawing comes from one file, <code>docs/data/architecture.json</code>. To add a stage, add an entry to <code>nodes</code> with a column and a row. To connect two stages, add an entry to <code>edges</code>. To record a new version, add it to <code>versions</code> and list its id in the <code>in</code> list of each variant that applies to it. Every field is explained in <a href="REPO/blob/main/docs/EDITING.md">EDITING.md</a>.</p>
      <p class="ah-muted">Try a change here first: edit the text and press Draw. Nothing is saved until the file in the repository is changed.</p>
      <textarea id="fl-json" spellcheck="false" aria-label="Contents of architecture.json"></textarea>
      <div class="ah-steps">
        <button class="ah-step" type="button" id="fl-apply">Draw</button>
        <button class="ah-step" type="button" id="fl-reset">Back to the published file</button>
        <button class="ah-step" type="button" id="fl-download">Download as architecture.json</button>
        <a class="ah-step" href="REPO/edit/main/docs/data/architecture.json">Edit the file on GitHub</a>
      </div>
      <p class="ah-muted" id="fl-json-msg" role="status"></p>
    </details>
  </section>
"""
EXTRA = """
  <section class="ah-page" id="experiments" hidden>
    <p>Experiments outside the main frozen tests: whether four models beat one, whether a larger model helps as the writer or the judge, and the retrieval stage. Most of them ran on development sets, so read them as leads and not as final results.</p>
    <div class="ah-stack" data-draw="extra-tables"></div>
  </section>
"""
FOOT = """
<footer class="site-foot">
  <span>Full write-ups in the repository:
    <a href="REPO/blob/main/ahaf_eval/V4_RESULTS.md">version 4, retrieval and Qwen 4</a> ·
    <a href="REPO/blob/main/ahaf_eval/DOMAIN_RESULTS.md">legal, medical and financial documents</a> ·
    <a href="REPO/blob/main/ahaf_eval/DOMAIN2_RESULTS.md">rebuilt financial set and stage 2</a> ·
    <a href="REPO/blob/main/ahaf_eval/V3_RESULTS.md">version 3</a> ·
    <a href="REPO/blob/main/README.md">how to run everything</a></span>
  <span>Every number on this page is read from a stored result file in the repository. Chart library: D3 (ISC licence).</span>
</footer>
"""


def swap(text, old, new):
    assert text.count(old) == 1, f"expected exactly one {old[:50]!r}, found {text.count(old)}"
    return text.replace(old, new)


def main():
    src = (H / "index.html").read_text()
    style = re.search(r"<style>(.*?)</style>", src, re.S).group(1)
    body = src[src.index('<div class="ah">'):src.index('<script src="app.js">')]
    body = swap(body, '    <button class="ah-tab" role="tab" data-tab="stages" aria-selected="false">Pipeline stages</button>\n',
                '    <button class="ah-tab" role="tab" data-tab="architecture" aria-selected="false">Architecture flow</button>\n'
                '    <button class="ah-tab" role="tab" data-tab="stages" aria-selected="false">Pipeline stages</button>\n')
    body = swap(body, '    <button class="ah-tab" role="tab" data-tab="limits" aria-selected="false">Limits and next steps</button>\n',
                '    <button class="ah-tab" role="tab" data-tab="experiments" aria-selected="false">Other experiments</button>\n'
                '    <button class="ah-tab" role="tab" data-tab="limits" aria-selected="false">Limits and next steps</button>\n')
    body = swap(body, '  <section class="ah-page" id="stages" hidden>', ARCH + '\n  <section class="ah-page" id="stages" hidden>')
    body = swap(body, '  <section class="ah-page" id="limits" hidden>', EXTRA + '\n  <section class="ah-page" id="limits" hidden>')
    body = swap(body, "Code and stored results: github.com/RW2523/ahaf-dgx-spark",
                f'Code and stored results: <a href="{REPO}">github.com/RW2523/ahaf-dgx-spark</a>')
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AHAF on the DGX Spark: results and architecture</title>
<meta name="description" content="What changed at each stage of the AHAF hallucination-assurance pipeline, how the architecture differs between versions, and what every test measured.">
<style>{SHELL_CSS.replace("DARK", DARK)}{style}</style>
</head>
<body>
<div class="site-bar"><span>AHAF evaluation · results as of 20 December 2026</span><span><a href="{REPO}">Code and stored results</a><button id="theme-toggle" class="ah-step" type="button">Dark mode</button></span></div>
<main id="dash-root">
{body}</main>
{FOOT}
<script src="vendor/d3.min.js"></script>
<script src="runtime.js"></script>
<script src="app.js"></script>
<script src="flow.js"></script>
<script src="extras.js"></script>
</body>
</html>
""".replace("REPO/", REPO + "/")
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    (DOCS / "index.html").write_text(page)
    shutil.copy(H / "app.js", DOCS / "app.js")
    names = []
    for p in sorted(DATA.glob("*.json")):
        shutil.copy(p, DOCS / "data" / p.name)
        names.append(p.name)
    (DOCS / ".nojekyll").write_text("")
    for need in ("runtime.js", "flow.js", "extras.js", "vendor/d3.min.js", "data/architecture.json", "data/extras.json"):
        assert (DOCS / need).exists(), f"docs/{need} is missing"
    print("wrote docs/index.html, docs/app.js and", len(names), "data files:", ", ".join(names))


if __name__ == "__main__":
    main()
