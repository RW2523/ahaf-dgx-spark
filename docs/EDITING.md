# Changing the dashboard

The site in this folder is served by GitHub Pages at https://rw2523.github.io/ahaf-dgx-spark/.
A push to `main` republishes it within a minute or two.

## Changing the architecture drawing

The whole drawing on the "Architecture flow" tab comes from `data/architecture.json`. No code has to change.

The fastest way to try a change is on the page itself: open "Change this drawing" at the bottom of that tab, edit the
text and press Draw. Mistakes are named in plain words. When it looks right, press "Download as architecture.json" and
replace `docs/data/architecture.json` with the downloaded file, or paste the text into the file on GitHub.

### `versions`

One entry per version of the pipeline, in the order the buttons should appear.

| Field | Meaning |
|---|---|
| `id` | Short name used everywhere else in the file, for example `v4`. |
| `label` | The name on the button. |
| `summary` | One sentence shown under the buttons. |
| `results` | Optional. The ending of the row ids in `data/results.json` (`original`, `fix`, `v3`, `v4`, `v4fast`). When set, the three measured numbers are shown for this version. |

### `nodes`

One entry per box.

| Field | Meaning |
|---|---|
| `id` | Short name, used by `edges`. |
| `stage` | The stage number shown in the corner. Leave `""` for a box that is not a stage. When it matches a stage on the "Pipeline stages" tab, a button links to that write-up. |
| `title` | The bold line in the box. |
| `col`, `row` | Where the box sits, counted from 0. Two boxes cannot share a place. |
| `span` | Optional. How many columns wide the box is. |
| `does` | One or two sentences on what the step is for, in every version. |
| `variants` | What the step looks like in each version (below). |

Each entry in `variants`:

| Field | Meaning |
|---|---|
| `in` | The version ids this description applies to. A version may appear in only one variant of a node. A version that appears in none means the step does not exist in that version. |
| `label` | The short line shown in the box. |
| `text` | What happens at this step in these versions. |
| `why` | Optional. The reasoning behind the change. |
| `result` | Optional. What was measured. |
| `off` | Optional. `true` draws the box dashed: the step is passed through without doing anything. |

The colours and tags are worked out from this: a box is "changed" when the version shown and the version it is
compared with use different variants, "new" when the compared version has none, and unmarked when they share one.

### `edges`

One entry per arrow.

| Field | Meaning |
|---|---|
| `from`, `to` | Node ids. |
| `label` | Optional. What is passed along. |
| `in` | Optional. The version ids that have this connection. Leave it out for a connection every version has. |

### Example: a new version with one new step

```json
{"id": "v5", "label": "Version 5", "summary": "Version 4-fast with an answer cache."}
```

Add `"v5"` to the `in` list of the variant each existing node should use, then add the new box and its arrow:

```json
{"id": "cache", "stage": "9", "title": "Answer cache", "col": 2, "row": 3,
 "does": "Returns a stored answer when the same question was already released.",
 "variants": [{"in": ["v5"], "label": "Keyed by question and document", "text": "...", "why": "...", "result": "..."}]}
```

```json
{"from": "outcome", "to": "cache", "label": "released answers", "in": ["v5"]}
```

## Changing the results

The charts and tables read `data/*.json`. Those files are written by scripts from the stored test results:

```bash
python3 ahaf_eval/dashboard_data.py && python3 ahaf_dashboard/build_site.py
```

`build_site.py` writes `index.html`, `app.js` and the nine result files. It never touches `data/architecture.json`,
`data/extras.json`, `runtime.js`, `flow.js`, `extras.js` or this file. The page text lives in
`ahaf_dashboard/index.html`; the stage write-ups live in `ahaf_eval/dashboard_stages.py`.

The tables on the "Other experiments" tab come from `data/extras.json`: add an entry with `title`, `columns` and `rows`
and it appears.

## Looking at it before pushing

```bash
python3 -m http.server 8791 --directory docs
```

Then open http://127.0.0.1:8791/. Opening `index.html` straight from the disk does not work, because a browser will not
load the data files that way.

## Links that open a particular view

Choices are kept in the address, so a link reopens the same view. For example
`?version=v4fast&base=v4&node=verify#architecture` opens the flow for version 4-fast compared with version 4, with
stage 7 selected.

The site always shows in light mode, whatever the reader's device is set to.
