// Architecture flow: drawn from data/architecture.json. Nothing about AHAF is written in this file, so a change to the
// pipeline is a change to that JSON file only. docs/EDITING.md explains the fields.
(function () {
  const NW = 204, NH = 108, GX = 76, GY = 78, PAD = 14;
  const FP = () => Object.assign({ version: 'v4', base: 'original', node: 'check' }, dash.params() || {});
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const arch = () => dash.data('architecture');
  const variantOf = (n, vid) => (n.variants || []).find((v) => (v.in || []).includes(vid));
  const vlabel = (a, vid) => { const v = a.versions.find((x) => x.id === vid); return v ? v.label : vid; };
  const nodeName = (n) => (n.stage ? 'Stage ' + n.stage + ', ' : '') + n.title;

  // ----- checks on the file, so a mistake in an edit is named instead of drawing nothing -----
  function problems(a) {
    const out = [];
    if (!a || typeof a !== 'object') return ['The file is not a JSON object.'];
    ['versions', 'nodes', 'edges'].forEach((k) => { if (!Array.isArray(a[k])) out.push('"' + k + '" must be a list.'); });
    if (out.length) return out;
    const vids = a.versions.map((v) => v.id), nids = a.nodes.map((n) => n.id), cells = {};
    a.versions.forEach((v, i) => { if (!v.id || !v.label) out.push('Version ' + (i + 1) + ' needs an "id" and a "label".'); });
    if (new Set(vids).size !== vids.length) out.push('Two versions share an id.');
    if (new Set(nids).size !== nids.length) out.push('Two nodes share an id.');
    a.nodes.forEach((n, i) => {
      const name = n.id || 'node ' + (i + 1);
      if (!n.id || !n.title) out.push(name + ': needs an "id" and a "title".');
      if (!Number.isInteger(n.col) || !Number.isInteger(n.row) || n.col < 0 || n.row < 0) out.push(name + ': "col" and "row" must be whole numbers from 0.');
      for (let c = n.col; c < n.col + (n.span || 1); c += 1) {
        const key = c + ',' + n.row;
        if (cells[key]) out.push(name + ' and ' + cells[key] + ' are in the same place (column ' + c + ', row ' + n.row + ').');
        cells[key] = name;
      }
      if (!Array.isArray(n.variants) || !n.variants.length) { out.push(name + ': needs at least one entry in "variants".'); return; }
      const seen = {};
      n.variants.forEach((v) => {
        if (!Array.isArray(v.in) || !v.in.length) out.push(name + ': a variant has no "in" list of versions.');
        (v.in || []).forEach((id) => {
          if (!vids.includes(id)) out.push(name + ': "' + id + '" is not a version id.');
          if (seen[id]) out.push(name + ': two variants both claim version "' + id + '".');
          seen[id] = true;
        });
      });
    });
    a.edges.forEach((e, i) => {
      if (!nids.includes(e.from) || !nids.includes(e.to)) out.push('Edge ' + (i + 1) + ' (' + e.from + ' to ' + e.to + ') names a node that does not exist.');
      (e.in || []).forEach((id) => { if (!vids.includes(id)) out.push('Edge ' + e.from + ' to ' + e.to + ': "' + id + '" is not a version id.'); });
    });
    return out;
  }
  window.ahafFlowProblems = problems;

  function statusOf(n, vid, base) {
    const cur = variantOf(n, vid), prev = variantOf(n, base);
    if (!cur) return 'absent';
    if (cur.off) return prev && prev !== cur ? 'switched off' : 'off';
    if (!prev || prev.off) return vid === base ? 'same' : 'new';
    return cur === prev ? 'same' : 'changed';
  }
  const edgeIn = (a, e, vid) => (!e.in || e.in.includes(vid)) && [e.from, e.to].every((id) => variantOf(a.nodes.find((n) => n.id === id), vid));
  function ok(box) {
    const d = arch();
    if (d.status === 'loading') return null;
    if (d.status !== 'ok') { box.replaceChildren(el('p', 'ah-err', 'The architecture file could not be loaded.')); return null; }
    const bad = problems(d.data);
    if (bad.length) {
      const ul = el('ul', 'ah-list');
      bad.slice(0, 8).forEach((b) => ul.append(el('li', '', b)));
      box.replaceChildren(el('p', 'ah-err', 'The architecture file has a mistake, so nothing is drawn:'), ul);
      return null;
    }
    return d.data;
  }
  function current(a) {
    const p = FP(), ids = a.versions.map((v) => v.id);
    const version = ids.includes(p.version) ? p.version : ids[ids.length - 1];
    const base = ids.includes(p.base) ? p.base : ids[0];
    const node = a.nodes.find((n) => n.id === p.node) || a.nodes[0];
    return { version, base, node };
  }

  // ----- version buttons and the "compare with" list -----
  dash.draw('flow-versions', (box) => {
    const a = ok(box); if (!a) return;
    const c = current(a), focused = box.contains(document.activeElement) ? document.activeElement.dataset.id : null;
    box.replaceChildren(...a.versions.map((v) => {
      const b = el('button', 'ah-step', v.label);
      b.type = 'button'; b.dataset.id = v.id;
      b.setAttribute('aria-pressed', String(v.id === c.version));
      b.addEventListener('click', () => dash.setParams({ version: v.id }));
      return b;
    }));
    if (focused) { const again = box.querySelector('[data-id="' + focused + '"]'); if (again) again.focus(); }
  });
  dash.draw('flow-base', (sel) => {
    const d = arch(); if (d.status !== 'ok' || problems(d.data).length) return;
    const a = d.data, c = current(a);
    if (sel.options.length !== a.versions.length) sel.replaceChildren(...a.versions.map((v) => { const o = el('option', '', v.label); o.value = v.id; return o; }));
    if (document.activeElement !== sel) sel.value = c.base;
    sel.onchange = () => dash.setParams({ base: sel.value });
  });

  // ----- what the chosen version is, with its measured result -----
  dash.draw('flow-summary', (box) => {
    const a = ok(box); if (!a) return;
    const c = current(a), v = a.versions.find((x) => x.id === c.version), b = a.versions.find((x) => x.id === c.base);
    const wrap = el('div', 'fl-summary');
    const head = el('p');
    head.append(el('b', '', v.label + '. '), document.createTextNode(v.summary || ''));
    wrap.append(head);
    const res = dash.data('results'), sets = dash.data('sets');
    if (res.status === 'ok' && v.results) {
      const row = res.data.find((r) => r.id === 'repliqa2_' + v.results);
      const was = b && b.results && b.id !== v.id ? res.data.find((r) => r.id === 'repliqa2_' + b.results) : null;
      const n = sets.status === 'ok' ? (sets.data.find((s) => s.set === 'repliqa2') || {}).requests : null;
      if (row) {
        const tiles = el('div', 'ah-tiles');
        [['hallucinated_per_100', 'Hallucinated answers per 100 requests', ''], ['correct_per_100_answerable', 'Correct answers per 100 answerable questions', ''],
          ['hallucinated_share_of_released', 'Hallucinated share of released answers', '%']].forEach(([f, label, unit]) => {
          const t = el('div', 'fl-stat');
          t.append(el('span', 'ah-tile-label', label), el('span', 'ah-big', row[f] === null || row[f] === undefined ? '—' : (+row[f]).toFixed(1) + unit));
          if (was && was[f] !== null && was[f] !== undefined) t.append(el('span', 'ah-was', b.label + ': ' + (+was[f]).toFixed(1) + unit));
          tiles.append(t);
        });
        wrap.append(tiles, el('p', 'ah-muted', 'Measured on ' + (n ? n.toLocaleString('en-US') + ' ' : '') + 'unseen questions (second RepLiQA sample), half of them unanswerable from the document.'));
      }
    }
    box.replaceChildren(wrap);
  });

  // ----- the drawing -----
  function rectOf(n) {
    const span = n.span || 1;
    return { x: PAD + n.col * (NW + GX), y: PAD + n.row * (NH + GY), w: span * NW + (span - 1) * GX, h: NH, col: n.col, row: n.row, span };
  }
  function route(a, b, k) {
    if (a.row === b.row) {
      const right = a.x < b.x, y = a.y + a.h / 2, x1 = right ? a.x + a.w : a.x, x2 = right ? b.x : b.x + b.w;
      return { d: `M${x1},${y}H${x2 + (right ? -3 : 3)}`, lx: (x1 + x2) / 2, ly: y - 9, anchor: 'middle' };
    }
    const down = a.row < b.row, y1 = down ? a.y + a.h : a.y, y2 = (down ? b.y : b.y + b.h) + (down ? -3 : 3);
    if (a.col === b.col && a.span === b.span) {
      const x = a.x + a.w / 2;
      return { d: `M${x},${y1}V${y2}`, lx: x + 9, ly: (y1 + y2) / 2 + 16, anchor: 'start' };
    }
    const right = b.x > a.x, sx = right ? 1 : -1, sy = down ? 1 : -1, r = 9;
    const x1 = a.x + a.w * (right ? 0.74 : 0.26), x2 = b.x + b.w * (right ? 0.26 : 0.74);
    const my = (y1 + y2) / 2 - 12 * sy + k * 12;
    return { d: `M${x1},${y1}V${my - r * sy}Q${x1},${my} ${x1 + r * sx},${my}H${x2 - r * sx}Q${x2},${my} ${x2},${my + r * sy}V${y2}`, lx: (x1 + x2) / 2, ly: my - 7, anchor: 'middle' };
  }

  dash.draw('flow', (box) => {
    const a = ok(box); if (!a) return;
    const c = current(a), focused = box.contains(document.activeElement) ? document.activeElement.dataset.id : null;
    const cols = Math.max(...a.nodes.map((n) => n.col + (n.span || 1))), rowsN = Math.max(...a.nodes.map((n) => n.row)) + 1;
    const W = PAD * 2 + cols * NW + (cols - 1) * GX, H = PAD * 2 + rowsN * NH + (rowsN - 1) * GY;
    const avail = box.clientWidth || W, fit = avail / W, scale = fit >= 1 ? 1 : fit >= 0.72 ? fit : 0.9;   // too narrow to shrink: keep it readable and scroll
    const canvas = el('div', 'fl-canvas');
    canvas.style.width = W + 'px'; canvas.style.height = H + 'px'; canvas.style.transform = 'scale(' + scale + ')';
    const holder = el('div', 'fl-holder');
    holder.style.width = W * scale + 'px'; holder.style.height = H * scale + 'px';

    const svg = d3.create('svg').attr('width', W).attr('height', H).attr('viewBox', `0 0 ${W} ${H}`).attr('aria-hidden', 'true');
    const defs = svg.append('defs');
    ['same', 'new', 'gone'].forEach((s) => {
      defs.append('marker').attr('id', 'fl-arrow-' + s).attr('viewBox', '0 0 10 10').attr('refX', 8).attr('refY', 5).attr('markerWidth', 7).attr('markerHeight', 7).attr('orient', 'auto-start-reverse')
        .append('path').attr('d', 'M0,0L10,5L0,10z').attr('class', 'fl-head fl-head-' + s);
    });
    const R = {}; a.nodes.forEach((n) => { R[n.id] = rectOf(n); });
    let elbows = 0;
    a.edges.forEach((e) => {
      const now = edgeIn(a, e, c.version), before = edgeIn(a, e, c.base);
      if (!now && !before) return;
      const st = now ? (before || c.version === c.base ? 'same' : 'new') : 'gone';
      const A = R[e.from], B = R[e.to], bent = A.row !== B.row && !(A.col === B.col && A.span === B.span);
      const p = route(A, B, bent ? elbows : 0); if (bent) elbows += 1;
      svg.append('path').attr('d', p.d).attr('class', 'fl-edge fl-edge-' + st).attr('marker-end', 'url(#fl-arrow-' + st + ')');
      if (e.label) svg.append('text').attr('x', p.lx).attr('y', p.ly).attr('text-anchor', p.anchor).attr('class', 'fl-elabel fl-elabel-' + st).text(e.label + (st === 'new' ? ' (new)' : st === 'gone' ? ' (removed)' : ''));
    });
    canvas.append(svg.node());

    a.nodes.forEach((n) => {
      const st = statusOf(n, c.version, c.base), v = variantOf(n, c.version), r = R[n.id];
      const b = el('button', 'fl-node');
      b.type = 'button'; b.dataset.id = n.id;
      b.dataset.status = st.replace(' ', '-');
      b.setAttribute('aria-pressed', String(n.id === c.node.id));
      b.style.left = r.x + 'px'; b.style.top = r.y + 'px'; b.style.width = r.w + 'px'; b.style.height = r.h + 'px';
      const top = el('span', 'fl-top');
      top.append(el('span', 'fl-stage', n.stage ? 'Stage ' + n.stage : ''));
      if (st !== 'same') top.append(el('span', 'fl-tag', st === 'absent' ? 'not in this version' : st));
      b.append(top, el('span', 'fl-title', n.title), el('span', 'fl-label', v ? v.label : ''));
      b.addEventListener('click', () => dash.setParams({ node: n.id }));
      canvas.append(b);
    });
    holder.append(canvas);
    box.replaceChildren(holder);
    if (W * scale > avail + 2) box.prepend(el('p', 'ah-muted', 'Scroll sideways to see the whole flow.'));
    if (focused) { const again = box.querySelector('[data-id="' + focused + '"]'); if (again) again.focus({ preventScroll: true }); }
  });

  // ----- the explanation of the chosen step -----
  dash.draw('flow-detail', (box) => {
    const a = ok(box); if (!a) return;
    const c = current(a), n = c.node, st = statusOf(n, c.version, c.base);
    const head = el('div', 'ah-stage-head');
    head.append(el('h2', '', nodeName(n)));
    head.append(el('span', 'ah-pill', st === 'same' ? (c.version === c.base ? vlabel(a, c.version) : 'Same as in ' + vlabel(a, c.base))
      : st === 'absent' ? 'Not in ' + vlabel(a, c.version) : st.charAt(0).toUpperCase() + st.slice(1) + ' since ' + vlabel(a, c.base)));
    const wrap = el('div', 'fl-detail');
    wrap.append(head, el('p', '', n.does || ''));
    const list = el('div', 'fl-vars');
    n.variants.forEach((v) => {
      const card = el('div', 'fl-var');
      const isNow = v.in.includes(c.version);
      if (isNow) card.dataset.current = 'true';
      const h = el('div', 'fl-var-head');
      h.append(el('span', 'fl-var-in', v.in.map((id) => vlabel(a, id)).join(', ') + (isNow ? ' (shown)' : '')), el('h3', '', v.label || ''));
      card.append(h);
      if (v.text) card.append(el('p', '', v.text));
      [['why', 'Why'], ['result', 'Measured']].forEach(([k, label]) => {
        if (!v[k]) return;
        const p = el('p'); p.append(el('span', 'fl-k', label + ': '), document.createTextNode(v[k])); card.append(p);
      });
      list.append(card);
    });
    wrap.append(list);
    const nav = el('div', 'ah-steps');
    const i = a.nodes.indexOf(n);
    [['Previous step', i - 1], ['Next step', i + 1]].forEach(([label, j]) => {
      const b = el('button', 'ah-step', label); b.type = 'button'; b.disabled = j < 0 || j >= a.nodes.length;
      b.addEventListener('click', () => dash.setParams({ node: a.nodes[j].id }));
      nav.append(b);
    });
    const stages = dash.data('stages');
    if (n.stage && stages.status === 'ok' && stages.data.some((s) => String(s.stage) === String(n.stage))) {
      const b = el('button', 'ah-step', 'Full write-up of stage ' + n.stage); b.type = 'button';
      b.addEventListener('click', () => { dash.setParams({ stage: String(n.stage) }); const t = document.querySelector('.ah-tab[data-tab="stages"]'); if (t) t.click(); });
      nav.append(b);
    }
    wrap.append(nav);
    box.replaceChildren(wrap);
  });

  // ----- everything that differs between the two chosen versions -----
  dash.draw('flow-changes', (box) => {
    const a = ok(box); if (!a) return;
    const c = current(a);
    const title = el('h2', '', 'What changed from ' + vlabel(a, c.base) + ' to ' + vlabel(a, c.version));
    if (c.version === c.base) { box.replaceChildren(title, el('p', 'ah-muted', 'These are the same version. Pick another version above, or another one to compare with.')); return; }
    const ul = el('ul', 'ah-list');
    a.nodes.forEach((n) => {
      const st = statusOf(n, c.version, c.base); if (st === 'same' || st === 'off') return;
      const cur = variantOf(n, c.version), prev = variantOf(n, c.base), li = el('li');
      const b = el('button', 'fl-link', nodeName(n)); b.type = 'button';
      b.addEventListener('click', () => dash.setParams({ node: n.id }));
      li.append(b, document.createTextNode(': ' + (prev ? 'was "' + prev.label + '"' : 'not there before') + (cur ? ', now "' + cur.label + '".' : ', removed.')));
      ul.append(li);
    });
    a.edges.forEach((e) => {
      const now = edgeIn(a, e, c.version), before = edgeIn(a, e, c.base); if (now === before) return;
      const name = (id) => a.nodes.find((n) => n.id === id).title;
      ul.append(el('li', '', (now ? 'New connection: ' : 'Connection removed: ') + name(e.from) + ' to ' + name(e.to) + (e.label ? ' (' + e.label + ').' : '.')));
    });
    if (!ul.children.length) ul.append(el('li', '', 'Nothing in the flow differs between these two versions.'));
    box.replaceChildren(title, ul);
  });

  // ----- try a change in the browser before committing the file -----
  const area = document.getElementById('fl-json'), msg = document.getElementById('fl-json-msg');
  let original = null;
  const say = (t, bad) => { if (msg) { msg.textContent = t; msg.className = bad ? 'ah-err fl-bad' : 'ah-muted'; } };
  dash.onData(() => {
    const d = arch();
    if (area && original === null && d.status === 'ok') { original = JSON.stringify(d.data, null, 2); area.value = original; }
  });
  const on = (id, f) => { const b = document.getElementById(id); if (b) b.addEventListener('click', f); };
  on('fl-apply', () => {
    let obj;
    try { obj = JSON.parse(area.value); } catch (e) { say('This is not valid JSON: ' + e.message, true); return; }
    const bad = problems(obj);
    if (bad.length) { say('Not drawn. ' + bad.slice(0, 4).join(' '), true); return; }
    dash.set('architecture', obj);
    say('Drawn from your edit. It lasts until you reload the page. To keep it, save it as docs/data/architecture.json in the repository.');
  });
  on('fl-reset', () => { if (original === null) return; area.value = original; dash.set('architecture', JSON.parse(original)); say('Back to the published file.'); });
  on('fl-download', () => {
    const url = URL.createObjectURL(new Blob([area.value], { type: 'application/json' }));
    const link = el('a'); link.href = url; link.download = 'architecture.json'; document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
})();
