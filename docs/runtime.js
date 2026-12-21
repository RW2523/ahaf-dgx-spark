// Page runtime for the stand-alone site. It loads the data files in data/, keeps the reader's choices in the
// address bar, and redraws every element marked data-draw="name" when the data or a choice changes.
// app.js and flow.js register the drawings; this file knows nothing about what they draw.
(function () {
  const FILES = ['results', 'sets', 'detectors', 'hard', 'losses', 'stage2', 'stages', 'stage_numbers', 'ledger', 'extras', 'architecture'];
  const KEYS = ['qset', 'metric', 'dmetric', 'lossys', 's2set', 'stage', 'version', 'base', 'node'];
  const LIGHT = ['#257de0', '#f47230', '#00b894', '#6a4ce2', '#ee7fac', '#008a17'];
  const DARK = ['#338ced', '#e76624', '#00a888', '#9887ef', '#e24d8b', '#0aac23'];
  const DATA = {}, STATUS = {}, draws = {}, hooks = [], calcs = {}, PARAMS = {};
  FILES.forEach((f) => { STATUS[f] = 'loading'; });
  new URLSearchParams(location.search).forEach((v, k) => { if (KEYS.includes(k)) PARAMS[k] = v; });

  const isDark = () => {
    const t = document.documentElement.dataset.theme;
    return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  };
  function run(name) {
    document.querySelectorAll('[data-draw="' + name + '"]').forEach((e) => {
      if (e.closest('[hidden]')) return;
      try { draws[name](e); } catch (err) { console.error('drawing "' + name + '" failed', err); }
    });
  }
  function rerun() { hooks.forEach((f) => f()); Object.keys(draws).forEach(run); }
  function syncUrl() {
    const q = new URLSearchParams();
    Object.keys(PARAMS).forEach((k) => q.set(k, PARAMS[k]));
    const s = q.toString();
    history.replaceState(null, '', location.pathname + (s ? '?' + s : '') + location.hash);
  }
  function rows(id) { const d = DATA[id]; return d && Array.isArray(d.rows) && !d.nodes ? d.rows : d; }

  window.dash = {
    get colors() { return isDark() ? DARK : LIGHT; },
    data(id) {
      if (calcs[id]) {
        const st = calcs[id].inputs.map((i) => STATUS[i] || 'missing');
        if (st.some((s) => s !== 'ok')) return { status: st.find((s) => s !== 'ok'), data: [] };
        return { status: 'ok', data: calcs[id].fn.apply(null, calcs[id].inputs.map(rows)) };
      }
      if (!(id in STATUS)) return { status: 'missing', data: [] };
      return STATUS[id] === 'ok' ? { status: 'ok', data: rows(id) } : { status: STATUS[id], data: [] };
    },
    set(id, value) { DATA[id] = value; STATUS[id] = 'ok'; rerun(); },      // used by the diagram editor
    onData(f) { hooks.push(f); },
    calc(id, o) { calcs[id] = o; },
    draw(name, f) { if (f) draws[name] = f; else run(name); },
    params() { return Object.assign({}, PARAMS); },
    setParams(o) { Object.assign(PARAMS, o); syncUrl(); rerun(); },
    setLink(name) { history.replaceState(null, '', location.pathname + location.search + '#' + name); rerun(); },
    refresh: rerun,
  };

  // theme: follows the system until the reader picks one
  const saved = (() => { try { return localStorage.getItem('ahaf-theme'); } catch (e) { return null; } })();
  const asked = new URLSearchParams(location.search).get('theme');                       // ?theme=dark or ?theme=light in a link
  const theme = asked === 'dark' || asked === 'light' ? asked : saved;
  if (theme === 'dark' || theme === 'light') document.documentElement.dataset.theme = theme;
  window.addEventListener('DOMContentLoaded', () => {
    const b = document.getElementById('theme-toggle');
    if (b) {
      const label = () => { b.textContent = isDark() ? 'Light mode' : 'Dark mode'; };
      label();
      b.addEventListener('click', () => {
        const next = isDark() ? 'light' : 'dark';
        document.documentElement.dataset.theme = next;
        try { localStorage.setItem('ahaf-theme', next); } catch (e) { /* private mode */ }
        label(); rerun();
      });
    }
    rerun();
    FILES.forEach((f) => {
      fetch('data/' + f + '.json', { cache: 'no-cache' })
        .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
        .then((j) => { DATA[f] = j; STATUS[f] = 'ok'; })
        .catch((err) => { STATUS[f] = 'error'; console.error('data/' + f + '.json did not load', err); })
        .then(rerun);
    });
    let t = null;
    window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(rerun, 120); });
  });
})();
