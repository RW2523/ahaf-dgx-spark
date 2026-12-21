"""Local preview of the dashboard page with a stand-in for the dashboard runtime.   python3 preview_build.py"""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
D = H.parent / "ahaf_eval" / "out" / "dashboard"
data = {p.stem: json.loads(p.read_text()) for p in sorted(D.glob("*.json"))}
page, app = (H / "index.html").read_text(), (H / "app.js").read_text()
html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>preview</title><style>
:root{--color-fg:#1c1b19;--color-fg-muted:#6b6862;--color-bg:#fbfaf7;--color-panel:#fff;--color-border-line:#e2dfd7;--color-ok:#1a7f4b;--color-warn:#a15c00;--color-bad:#b3261e;
--font-anthropic-sans:system-ui,sans-serif;--font-anthropic-serif:Georgia,serif;--cds-chart-muted:#a9a59c;--cds-chart-status-critical:#c0392b}
THEME body{margin:0;background:var(--color-bg);padding:20px;font-family:system-ui}
.dash-select{font:inherit;padding:6px 28px 6px 10px;border:1px solid var(--color-border-line);border-radius:8px;background-color:var(--color-panel);color:var(--color-fg)}
</style></head><body><div id="dash-root"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<script>
const DATA=__DATA__, PAGE=__PAGE__, APP=__APP__, PARAMS=__PARAMS__;
const draws={}, hooks=[], calcs={};
function run(name){document.querySelectorAll('[data-draw="'+name+'"]').forEach(function(e){if(e.closest('[hidden]'))return;draws[name](e)})}
function rerun(){hooks.forEach(function(f){f()});Object.keys(draws).forEach(run)}
window.dash={colors:['#2a6fdb','#d9822b','#1f9d8f','#8250c4','#c2410c','#64748b'],
 data:function(id){if(calcs[id]){var v=calcs[id].inputs.map(function(i){return DATA[i].rows});return {status:'ok',data:calcs[id].fn.apply(null,v)}}return DATA[id]?{status:'ok',data:DATA[id].rows}:{status:'missing',data:[]}},
 onData:function(f){hooks.push(f)},calc:function(id,o){calcs[id]=o},draw:function(n,f){if(f)draws[n]=f;else run(n)},
 params:function(){return Object.assign({},PARAMS)},setParams:function(o){Object.assign(PARAMS,o);rerun()},resetParams:function(){},setLink:function(n){history.replaceState(null,'','#'+n);rerun()},refresh:function(){}};
document.getElementById('dash-root').innerHTML=PAGE.replace(/<script[^>]*><.script>/,'');
window.onerror=function(m,s,l){document.title='ERROR '+m+' @'+l};
(new Function(APP))();
rerun(); addEventListener('resize',rerun);
const q=new URLSearchParams(location.search); if(q.get('tab')){document.querySelector('[data-tab="'+q.get('tab')+'"]').click()} if(q.get('p')){dash.setParams(JSON.parse(q.get('p')))}
</script></body></html>"""
dark = ":root{--color-fg:#ecebe6;--color-fg-muted:#a3a097;--color-bg:#1b1a18;--color-panel:#262522;--color-border-line:#3a3833;--color-ok:#5fcf8f;--color-warn:#e0a458;--color-bad:#f08a80}"
params = {"qset": "repliqa2", "metric": "hallucinated_per_100", "dmetric": "hallucinated_share_of_released", "lossys": "Version 4", "s2set": "medical", "stage": "5"}
for name, theme in (("preview.html", ""), ("preview_dark.html", dark)):
    js = lambda v: json.dumps(v).replace("</", "<\\/")
    out = html.replace("THEME", theme).replace("__DATA__", js(data)).replace("__PAGE__", js(page)).replace("__APP__", js(app)).replace("__PARAMS__", js(params))
    (H / name).write_text(out)
print("wrote preview.html, preview_dark.html")
