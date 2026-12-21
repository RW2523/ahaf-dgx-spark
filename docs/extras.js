// "Other experiments" tab: one card per table in data/extras.json. Add a table there and it appears here.
(function () {
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const GROUPS = { models: 'How many models, and how large', judges: 'Qwen 4 as the judge', retrieval: 'Retrieval (stage 3)' };
  dash.draw('extra-tables', (box) => {
    const d = dash.data('extras');
    if (d.status === 'loading') return;
    if (d.status !== 'ok') { box.replaceChildren(el('p', 'ah-err', 'This part could not load its data.')); return; }
    const out = [];
    let last = null;
    d.data.forEach((t) => {
      if (t.group !== last) { last = t.group; out.push(el('h2', '', GROUPS[t.group] || t.group)); }
      const card = el('div', 'ah-card');
      card.id = 'x-' + t.id;
      card.append(el('h3', '', t.title));
      if (t.note) card.append(el('p', 'ah-muted', t.note));
      const scroll = el('div', 'ah-scroll'), table = el('table', 'ah-table'), head = el('tr'), body = el('tbody');
      t.columns.forEach((c) => head.append(el('th', '', c)));
      t.rows.forEach((r) => { const tr = el('tr'); r.forEach((c) => tr.append(el('td', '', c))); body.append(tr); });
      const thead = el('thead'); thead.append(head); table.append(thead, body); scroll.append(table);
      card.append(scroll);
      if (t.takeaway) card.append(el('p', '', t.takeaway));
      if (t.source) card.append(el('p', 'ah-muted', 'Results file: ' + t.source));
      out.push(card);
    });
    box.replaceChildren(...out);
  });
})();
