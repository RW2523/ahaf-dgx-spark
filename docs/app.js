// AHAF results dashboard. Text lives in index.html; this file draws what the data decides.
const TARGET = 10;                                            // the paper's target: at most 10% of released answers hallucinated
const SYSTEMS = ['Best single model, no gate', 'Original', 'First fix', 'Version 3', 'Version 4', 'Version 4-fast'];
const SLUG = { 'Best single model, no gate': 'nogate', 'Original': 'original', 'First fix': 'fix', 'Version 3': 'v3', 'Version 4': 'v4', 'Version 4-fast': 'v4fast' };
const GATED = ['Original', 'Version 3', 'Version 4', 'Version 4-fast'];
const METRICS = {
  hallucinated_per_100: { label: 'Hallucinated answers per 100 requests', unit: '', lower: true },
  correct_per_100_answerable: { label: 'Correct answers per 100 answerable questions', unit: '', lower: false },
  hallucinated_share_of_released: { label: 'Hallucinated share of released answers', unit: '%', lower: true },
};
const DOC_SETS = ['repliqa2', 'legal', 'medical', 'finance2'];
const OUTCOMES = ['Released, correct', 'Refusal released', 'Stopped at stages 5 and 6', 'Cancelled by the stage 7 verifier', 'Released, wrong'];
const f1 = d3.format('.1f');
const f3 = d3.format('.3f');
const num = (v) => (v === null || v === undefined || v === '' || Number.isNaN(+v) ? null : +v);
const show = (v, unit) => (num(v) === null ? '—' : f1(+v) + (unit || ''));
const P = () => Object.assign({ qset: 'repliqa2', metric: 'hallucinated_per_100', dmetric: 'hallucinated_share_of_released', lossys: 'Version 4', s2set: 'medical', stage: '5' }, dash.params() || {});
const color = (i) => dash.colors[i % dash.colors.length];
const BAD = 'var(--cds-chart-status-critical, var(--color-bad))';

// One row per question set and one column per version, for the measure chosen on the page.
dash.calc('by_set', {
  inputs: ['results'],
  title: 'Chosen measure by question set and version',
  description: 'Each cell is the chosen measure for one version on one question set, read from the results rows.',
  fn: (results) => {
    const slug = { 'Best single model, no gate': 'nogate', 'Original': 'original', 'First fix': 'fix', 'Version 3': 'v3', 'Version 4': 'v4', 'Version 4-fast': 'v4fast' };
    const metric = (dash.params() || {}).metric || 'hallucinated_per_100';
    const bySet = new Map();
    results.forEach((r) => {
      if (!bySet.has(r.set)) bySet.set(r.set, { set_label: r.set_label, set_order: r.set_order, requests: r.requests, role: r.role });
      bySet.get(r.set)[slug[r.system]] = r[metric];
    });
    return [...bySet.values()].sort((a, b) => a.set_order - b.set_order);
  },
});

// One row per detector and one column per question set.
dash.calc('detector_table', {
  inputs: ['detectors'],
  title: 'Detector quality by question set',
  description: 'AUROC of each detector on each question set, one row per detector.',
  fn: (detectors) => {
    const byName = new Map();
    detectors.forEach((r) => {
      if (!byName.has(r.detector)) byName.set(r.detector, { detector: r.detector, detector_order: r.detector_order });
      byName.get(r.detector)[r.set] = r.auroc;
    });
    return [...byName.values()].sort((a, b) => a.detector_order - b.detector_order);
  },
});

// ---------- helpers ----------
function ready(el, ...ids) {
  const st = ids.map((id) => dash.data(id).status);
  if (st.includes('loading')) return false;
  el.classList.remove('dash-skeleton');
  if (st.every((s) => s === 'ok')) return true;
  el.replaceChildren();
  if (st.includes('error') || st.includes('missing')) {
    const p = document.createElement('p');
    p.className = 'ah-err';
    p.textContent = 'This part could not load its data.';
    el.append(p);
  } else if (!el.closest('table') && el.tagName !== 'SELECT') el.textContent = '—';
  return false;
}
function tipFor(box) {
  const t = document.createElement('div');
  t.className = 'ah-tip';
  t.hidden = true;
  box.append(t);
  return {
    show(evt, lines) {
      t.replaceChildren(...lines.map((line, i) => { const d = document.createElement('div'); d.textContent = line; if (!i) d.className = 'ah-tip-h'; return d; }));
      t.hidden = false;
      const r = box.getBoundingClientRect();
      let x = evt.clientX - r.left + 14;
      let y = evt.clientY - r.top + 14;
      if (x + t.offsetWidth > r.width) x = Math.max(0, evt.clientX - r.left - t.offsetWidth - 10);
      if (y + t.offsetHeight > r.height + 40) y = Math.max(0, evt.clientY - r.top - t.offsetHeight - 10);
      t.style.left = x + 'px';
      t.style.top = y + 'px';
    },
    hide() { t.hidden = true; },
  };
}
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function td(text, cls) { const c = document.createElement('td'); if (cls) c.className = cls; c.textContent = text; return c; }

// A grouped column chart: one group per question set, one column per version.
function groupedBars(box, { groups, series, value, title, unit, ref, max, note }) {
  box.replaceChildren();
  const W = Math.max(280, box.clientWidth || 600);
  const H = 250;
  const m = { top: 12, right: 8, bottom: 30, left: 34 };
  const svg = d3.select(box).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img').attr('aria-label', title);
  const vals = groups.flatMap((g) => series.map((s) => num(value(g, s)))).filter((v) => v !== null);
  const top = max || Math.max(d3.max(vals) || 1, ref || 0) * 1.08;
  const y = d3.scaleLinear().domain([0, top]).range([H - m.bottom, m.top]);
  const x0 = d3.scaleBand().domain(groups.map((g) => g.key)).range([m.left, W - m.right]).paddingInner(0.22).paddingOuter(0.08);
  const x1 = d3.scaleBand().domain(series).range([0, x0.bandwidth()]).padding(0.12);
  const ticks = y.ticks(4);
  svg.append('g').selectAll('line').data(ticks).join('line').attr('x1', m.left).attr('x2', W - m.right).attr('y1', (d) => y(d)).attr('y2', (d) => y(d))
    .style('stroke', 'var(--cds-chart-grid, var(--color-border-line))').style('stroke-width', 1);
  svg.append('g').selectAll('text').data(ticks).join('text').attr('x', m.left - 6).attr('y', (d) => y(d)).attr('dy', '0.32em').attr('text-anchor', 'end').text((d) => d + (unit || ''));
  svg.append('g').selectAll('text').data(groups).join('text').attr('x', (g) => x0(g.key) + x0.bandwidth() / 2).attr('y', H - 10).attr('text-anchor', 'middle').text((g) => g.label);
  const tip = tipFor(box);
  const cells = groups.flatMap((g) => series.map((s, i) => ({ g, s, i, v: num(value(g, s)) })));
  svg.append('g').selectAll('path').data(cells.filter((c) => c.v !== null)).join('path')
    .attr('d', (c) => {
      const x = x0(c.g.key) + x1(c.s); const w = x1.bandwidth(); const yy = y(c.v); const h = Math.max(1.5, y(0) - yy); const r = Math.min(4, w / 2, h);
      return `M${x},${y(0)}V${y(0) - h + r}a${r},${r} 0 0 1 ${r},${-r}H${x + w - r}a${r},${r} 0 0 1 ${r},${r}V${y(0)}Z`;
    })
    .style('fill', (c) => color(c.i))
    .on('pointermove', (evt, c) => tip.show(evt, [`${c.g.label}, ${c.s}`, `${f1(c.v)}${unit || ''}`].concat(note ? [note(c.g, c.s)] : [])))
    .on('pointerleave', () => tip.hide());
  if (ref) svg.append('line').attr('x1', m.left).attr('x2', W - m.right).attr('y1', y(ref)).attr('y2', y(ref)).style('stroke', 'var(--cds-chart-reference, var(--color-fg-muted))').style('stroke-width', 1.5).style('stroke-dasharray', '5 4');
  svg.append('line').attr('x1', m.left).attr('x2', W - m.right).attr('y1', y(0)).attr('y2', y(0)).style('stroke', 'var(--cds-chart-axis, var(--color-border-line))');
}

// ---------- small text drawings ----------
dash.draw('target', (e) => { e.textContent = TARGET + '%'; });

dash.draw('cell', (e) => {
  const id = e.dataset.source;
  const d = dash.data(id);
  if (d.status === 'loading') return;
  const [k, v] = (e.dataset.where || '').split('=');
  const row = d.status === 'ok' ? d.data.find((r) => String(r[k]) === v) : null;
  const val = row ? row[e.dataset.field] : null;
  if (val === null || val === undefined) { e.textContent = '—'; return; }
  e.textContent = typeof val === 'number' ? (e.dataset.fmt === 'int' ? d3.format(',')(val) : f1(val) + (e.dataset.fmt === 'pct' ? '%' : '')) : String(val);
});

// ---------- overview ----------
dash.draw('set-options', (sel) => {
  const d = dash.data('sets');
  if (d.status !== 'ok') return;
  sel.replaceChildren(...d.data.slice().sort((a, b) => a.set_order - b.set_order).map((r) => new Option(`${r.set_label} (${r.requests})`, r.set)));
  sel.value = P().qset;
  sel.onchange = () => dash.setParams({ qset: sel.value });
});

dash.draw('set-role', (e) => {
  const d = dash.data('sets');
  if (d.status !== 'ok') return;
  const row = d.data.find((r) => r.set === P().qset);
  e.dataset.field = 'role';
  e.dataset.where = 'set=' + P().qset;
  e.textContent = row ? `${row.documents}. ${row.role}.` : '—';
});

dash.draw('version-bars', (box) => {
  if (!ready(box, 'results')) return;
  const p = P();
  const M = METRICS[p.metric];
  const rows = dash.data('results').data.filter((r) => r.set === p.qset).sort((a, b) => a.system_order - b.system_order);
  box.replaceChildren();
  const tip = tipFor(box);
  const grid = el('div', 'ah-hb');
  grid.setAttribute('role', 'img');
  grid.setAttribute('aria-label', `${M.label}, by version, on ${rows[0] ? rows[0].set_label : 'the chosen set'}`);
  const vals = rows.map((r) => num(r[p.metric])).filter((v) => v !== null);
  const isShare = p.metric === 'hallucinated_share_of_released';
  const top = p.metric === 'correct_per_100_answerable' ? 100 : Math.max(d3.max(vals) || 1, isShare ? TARGET : 0) * 1.05;
  rows.forEach((r) => {
    const v = num(r[p.metric]);
    const track = el('div', 'ah-hb-t');
    if (v !== null) {
      const bar = el('div', 'ah-hb-b');
      bar.style.width = (100 * v / top) + '%';
      bar.style.background = r.system === 'Best single model, no gate' ? 'var(--cds-chart-muted, var(--color-fg-muted))' : color(0);
      track.append(bar);
    }
    if (isShare) { const ref = el('div', 'ah-hb-r'); ref.style.left = (100 * TARGET / top) + '%'; track.append(ref); }
    const lines = [r.system + (r.note ? ` (${r.note})` : ''), `${M.label}: ${show(v, M.unit)}`];
    track.addEventListener('pointermove', (evt) => tip.show(evt, lines));
    track.addEventListener('pointerleave', () => tip.hide());
    grid.append(el('div', 'ah-hb-l', r.system), track, el('div', 'ah-hb-v', show(v, M.unit)));
  });
  box.append(grid);
});

dash.draw('tradeoff', (box) => {
  if (!ready(box, 'results')) return;
  const p = P();
  const rows = dash.data('results').data.filter((r) => r.set === p.qset && num(r.correct_per_100_answerable) !== null && num(r.hallucinated_per_100) !== null);
  box.replaceChildren();
  const W = Math.max(280, box.clientWidth || 500);
  const H = 270;
  const m = { top: 14, right: 14, bottom: 44, left: 40 };
  const svg = d3.select(box).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('role', 'img')
    .attr('aria-label', 'Hallucinated answers per 100 requests against correct answers per 100 answerable questions, one dot per version');
  const xmin = Math.min(d3.min(rows, (r) => r.correct_per_100_answerable) - 6, 86);
  const x = d3.scaleLinear().domain([Math.max(0, Math.floor(xmin / 10) * 10), 100]).range([m.left, W - m.right]);
  const y = d3.scaleLinear().domain([0, (d3.max(rows, (r) => r.hallucinated_per_100) || 1) * 1.12]).range([H - m.bottom, m.top]);
  const grid = 'var(--cds-chart-grid, var(--color-border-line))';
  svg.append('g').selectAll('line').data(y.ticks(4)).join('line').attr('x1', m.left).attr('x2', W - m.right).attr('y1', (d) => y(d)).attr('y2', (d) => y(d)).style('stroke', grid);
  svg.append('g').selectAll('text').data(y.ticks(4)).join('text').attr('x', m.left - 6).attr('y', (d) => y(d)).attr('dy', '0.32em').attr('text-anchor', 'end').text((d) => d);
  const xt = x.ticks(W < 420 ? 3 : 5);
  svg.append('g').selectAll('text').data(xt).join('text').attr('x', (d) => x(d)).attr('y', H - m.bottom + 16).attr('text-anchor', 'middle').text((d) => d);
  svg.append('text').attr('x', (m.left + W - m.right) / 2).attr('y', H - 6).attr('text-anchor', 'middle').text('Correct answers per 100 answerable questions');
  svg.append('text').attr('x', m.left - 30).attr('y', m.top - 2).attr('text-anchor', 'start').text('Hallucinated per 100 requests');
  const tip = tipFor(box);
  const pts = rows.map((r) => ({ r, px: x(r.correct_per_100_answerable), py: y(r.hallucinated_per_100) })).sort((a, b) => b.py - a.py);
  const placed = [];
  pts.forEach((pt) => {                                      // labels sit left of the dot; from the bottom up, lift one that would overlap
    let ly = Math.min(pt.py + 4, H - m.bottom - 3);
    placed.forEach((q) => { if (ly > q.ly - 13 && Math.abs(q.px - pt.px) < 130) ly = q.ly - 13; });
    pt.ly = ly;
    placed.push(pt);
  });
  svg.append('g').selectAll('circle').data(pts).join('circle').attr('cx', (d) => d.px).attr('cy', (d) => d.py).attr('r', 5.5)
    .style('fill', (d) => (d.r.system === 'Best single model, no gate' ? 'var(--cds-chart-muted, var(--color-fg-muted))' : color(0)))
    .style('stroke', 'var(--color-panel)').style('stroke-width', 2)
    .on('pointermove', (evt, d) => tip.show(evt, [d.r.system, `Hallucinated per 100 requests: ${f1(d.r.hallucinated_per_100)}`, `Correct per 100 answerable: ${f1(d.r.correct_per_100_answerable)}`]))
    .on('pointerleave', () => tip.hide());
  svg.append('g').selectAll('text').data(pts).join('text').attr('class', 'ah-pt').attr('x', (d) => d.px - 9).attr('y', (d) => d.ly).attr('text-anchor', 'end')
    .text((d) => (d.r.system === 'Best single model, no gate' ? 'No gate' : d.r.system));
});

dash.draw('by-set-rows', (body) => {
  if (!ready(body, 'by_set')) return;
  const unit = METRICS[P().metric].unit;
  body.replaceChildren(...dash.data('by_set').data.map((r) => {
    const tr = document.createElement('tr');
    tr.append(td(r.set_label), td(String(r.requests)));
    ['nogate', 'original', 'fix', 'v3', 'v4', 'v4fast'].forEach((k) => tr.append(td(show(r[k], unit))));
    return tr;
  }));
});

// ---------- pipeline stages ----------
dash.draw('stage-text', (e) => {
  const d = dash.data('stages');
  if (d.status !== 'ok') return;
  const stage = P().stage;
  const row = d.data.find((r) => String(r.stage) === stage);
  e.dataset.where = 'stage=' + stage;
  e.textContent = row ? String(row[e.dataset.field]) : '—';
});

dash.draw('stage-number-rows', (body) => {
  if (!ready(body, 'stage_numbers')) return;
  const rows = dash.data('stage_numbers').data.filter((r) => String(r.stage) === P().stage);
  body.replaceChildren(...rows.map((r) => {
    const tr = document.createElement('tr');
    tr.dataset.key = r.id;
    tr.append(td(r.measure), td(String(r.before)), td(String(r.after)));
    return tr;
  }));
});

dash.draw('ledger-rows', (body) => {
  if (!ready(body, 'ledger')) return;
  body.replaceChildren(...dash.data('ledger').data.map((r) => {
    const tr = document.createElement('tr');
    tr.append(td(r.attack), td(r.original, r.original === 'Caught' ? 'ah-caught' : 'ah-missed'), td(r.updated, r.updated === 'Caught' ? 'ah-caught' : 'ah-missed'));
    return tr;
  }));
});

// ---------- legal, medical, financial ----------
dash.draw('doc-bars', (box) => {
  if (!ready(box, 'results')) return;
  const p = P();
  const M = METRICS[p.dmetric];
  const rows = dash.data('results').data;
  const groups = DOC_SETS.map((s) => rows.find((r) => r.set === s)).filter(Boolean).map((r) => ({ key: r.set, label: r.set_short }));
  const cell = (g, s) => { const r = rows.find((q) => q.set === g.key && q.system === s); return r ? r[p.dmetric] : null; };
  groupedBars(box, { groups, series: GATED, value: cell, title: `${M.label} by kind of document and version`, unit: M.unit,
    ref: p.dmetric === 'hallucinated_share_of_released' ? TARGET : null, max: p.dmetric === 'correct_per_100_answerable' ? 100 : null });
});

dash.draw('loss-bars', (box) => {
  if (!ready(box, 'losses')) return;
  const sys = P().lossys;
  const rows = dash.data('losses').data.filter((r) => r.system === sys);
  box.replaceChildren();
  const tip = tipFor(box);
  const grid = el('div', 'ah-st');
  grid.setAttribute('role', 'img');
  grid.setAttribute('aria-label', `What ${sys} did with the answerable questions, by kind of document`);
  DOC_SETS.forEach((s) => {
    const part = rows.filter((r) => r.set === s).sort((a, b) => a.outcome_order - b.outcome_order);
    if (!part.length) return;
    const track = el('div', 'ah-st-t');
    part.forEach((r) => {
      if (!r.requests) return;
      const seg = el('div', 'ah-st-s', r.per_100 >= 9 ? f1(r.per_100) : '');
      seg.style.flex = `${r.requests} 0 0`;
      const i = OUTCOMES.indexOf(r.outcome);
      seg.style.background = i === 4 ? BAD : color(i);
      seg.addEventListener('pointermove', (evt) => tip.show(evt, [`${r.set_short}: ${r.outcome}`, `${r.requests} of ${r.answerable} answerable questions (${f1(r.per_100)} per 100)`]));
      seg.addEventListener('pointerleave', () => tip.hide());
      track.append(seg);
    });
    grid.append(el('div', 'ah-hb-l', part[0].set_short), track);
  });
  box.append(grid);
});

dash.draw('s2-options', (sel) => {
  const d = dash.data('stage2');
  if (d.status !== 'ok') return;
  const seen = new Map();
  d.data.forEach((r) => seen.set(r.set, r.set_short));
  sel.replaceChildren(...[...seen].map(([k, label]) => new Option(label, k)));
  sel.value = seen.has(P().s2set) ? P().s2set : sel.options[0] && sel.options[0].value;
  sel.onchange = () => dash.setParams({ s2set: sel.value });
});

dash.draw('s2-flagged', (e) => {
  const d = dash.data('stage2');
  if (d.status !== 'ok') return;
  const row = d.data.find((r) => r.set === P().s2set);
  e.dataset.field = 'flagged';
  e.dataset.where = 'set=' + P().s2set;
  e.textContent = row ? `${row.flagged} of ${row.requests} (keyword list ${row.by_keyword}, classifier ${row.by_judge})` : '—';
});

dash.draw('s2-rows', (body) => {
  if (!ready(body, 'stage2')) return;
  const rows = dash.data('stage2').data.filter((r) => r.set === P().s2set);
  body.replaceChildren(...rows.map((r) => {
    const tr = document.createElement('tr');
    tr.dataset.key = r.id;
    tr.append(td(r.system), td(r.limits, 'ah-left'), td(show(r.hallucinated_per_100)), td(show(r.correct_per_100_answerable)), td(show(r.hallucinated_share_of_released)));
    return tr;
  }));
});

// ---------- detectors and hard cases ----------
dash.draw('detector-rows', (body) => {
  if (!ready(body, 'detector_table')) return;
  const rows = dash.data('detector_table').data;
  const best = {};
  ['repliqa2', 'legal', 'medical', 'finance', 'finance2'].forEach((k) => { best[k] = d3.max(rows, (r) => num(r[k])); });
  body.replaceChildren(...rows.map((r) => {
    const tr = document.createElement('tr');
    tr.append(td(r.detector));
    Object.keys(best).forEach((k) => { const c = td(num(r[k]) === null ? '—' : f3(r[k])); if (num(r[k]) !== null && num(r[k]) === best[k]) c.style.fontWeight = '600'; tr.append(c); });
    return tr;
  }));
});

dash.draw('hard-bars', (box) => {
  if (!ready(box, 'hard')) return;
  const rows = dash.data('hard').data;
  const groups = DOC_SETS.map((s) => rows.find((r) => r.set === s)).filter(Boolean).map((r) => ({ key: r.set, label: `${r.set_short} (${r.requests})` }));
  const find = (g, s) => rows.find((q) => q.set === g.key && q.system === s);
  groupedBars(box, { groups, series: GATED, value: (g, s) => { const r = find(g, s); return r ? r.stopped_share : null; }, title: 'Share of the hardest requests where nothing hallucinated was released', unit: '%', max: 100,
    note: (g, s) => { const r = find(g, s); return r ? `${r.stopped} of ${r.requests} requests` : ''; } });
});

dash.draw('hard-rows', (body) => {
  if (!ready(body, 'hard')) return;
  const rows = dash.data('hard').data.filter((r) => DOC_SETS.includes(r.set) && GATED.includes(r.system))
    .sort((a, b) => DOC_SETS.indexOf(a.set) - DOC_SETS.indexOf(b.set) || a.system_order - b.system_order);
  body.replaceChildren(...rows.map((r) => {
    const tr = document.createElement('tr');
    tr.dataset.key = r.id;
    tr.append(td(r.set_short), td(r.system), td(String(r.requests)), td(String(r.stopped)), td(show(r.stopped_share)));
    return tr;
  }));
});

// ---------- controls outside drawings: listeners, classes and attributes only ----------
function openTab(name, link) {
  const pages = document.querySelectorAll('#dash-root .ah-page');
  if (![...pages].some((s) => s.id === name)) return;
  pages.forEach((s) => { s.hidden = s.id !== name; });
  document.querySelectorAll('#dash-root .ah-tab').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
  if (link) dash.setLink(name);
}
document.querySelectorAll('#dash-root .ah-tab').forEach((b) => b.addEventListener('click', () => openTab(b.dataset.tab, true)));
document.querySelectorAll('#dash-root .ah-step').forEach((b) => b.addEventListener('click', () => dash.setParams({ stage: b.dataset.stage })));
[['#pick-metric', 'metric'], ['#pick-dmetric', 'dmetric'], ['#pick-lossys', 'lossys']].forEach(([sel, name]) => {
  document.querySelectorAll('#dash-root ' + sel).forEach((s) => s.addEventListener('change', () => dash.setParams({ [name]: s.value })));
});

dash.onData(() => {
  const p = P();
  document.querySelectorAll('#dash-root .ah-step').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.stage === p.stage)));
  document.querySelectorAll('#dash-root #ledger-wrap').forEach((w) => { w.hidden = p.stage !== '8'; });
  const WITH_NUMBERS = ['2', '3', '4', '5', '5b', '6', '7', '8', 'R'];
  document.querySelectorAll('#dash-root #stage-numbers-wrap').forEach((w) => { w.hidden = !WITH_NUMBERS.includes(p.stage); });
  document.querySelectorAll('#dash-root #pick-metric').forEach((s) => { if (document.activeElement !== s) s.value = p.metric; });
  document.querySelectorAll('#dash-root #pick-dmetric').forEach((s) => { if (document.activeElement !== s) s.value = p.dmetric; });
  document.querySelectorAll('#dash-root #pick-lossys').forEach((s) => { if (document.activeElement !== s) s.value = p.lossys; });
  document.querySelectorAll('#dash-root #bars-ref').forEach((w) => { w.hidden = p.metric !== 'hallucinated_share_of_released'; });
  document.querySelectorAll('#dash-root #doc-ref').forEach((w) => { w.hidden = p.dmetric !== 'hallucinated_share_of_released'; });
  document.querySelectorAll('#dash-root .ah-sw').forEach((s) => { s.style.background = s.dataset.series === 'bad' ? BAD : color(+s.dataset.series || 0); });
});

const first = (location.hash || '').replace('#', '');
if (first) openTab(first, false);
