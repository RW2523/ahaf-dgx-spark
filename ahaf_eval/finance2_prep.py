"""A second financial set with checked "unanswerable" labels.   (2026-12-20, after domain_eval.py)

Why: the first financial set (domain_prep.py) made a question unanswerable by removing the paragraph TAT-QA marks as its
source. Financial reports repeat themselves, and 21 of the 28 such questions that were read could still be answered from
the text that was left (out/domain/finance_label_audit.json).

This set uses table lookups, where "the value is gone" can be checked:

  unanswerable   a question whose answer is one cell of the table (TAT-QA: span, from the table, no derivation). The
                 whole row is removed. Kept only if the value appears nowhere else, no paragraph gives a number that
                 starts with its first three digits or equals it rounded to two or three figures, no other row has the
                 same label, no sentence that names the row holds a figure, and the row is not a total, a ratio or a
                 percentage.
  answerable     another question from the same report that the context still answers: a table lookup in a row that is
                 still there, or a text question whose answer is in the paragraphs. Same context.

Reports used by the first financial set or its reserve are excluded.

    python3 -I finance2_prep.py candidates     -> out/domain2/finance2_candidates.json  (pairs, in a fixed order)
    python3 -I finance2_prep.py show A B       print unanswerable candidates A..B-1 for the blind label check
    python3 -I finance2_prep.py pool           candidates minus the ones rejected in out/domain2/label_check.json
                                               -> out/live_items_finance2_pool.json  (every accepted pair)
    python3 -I finance2_prep.py final          after the answers exist: drop pairs where a model's answer states the
                                               removed value (it could be worked out), keep the first N pairs
                                               -> out/live_items_finance2.json
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT, DATA, D2 = HERE / "out", HERE / "data", HERE / "out" / "domain2"
SEED, N, CAND, POOL, MAX_WORDS = 2027, 150, 260, 10 ** 6, 700
DERIVED = re.compile(r"\b(total|totals|subtotal|sub-total|sum|difference|margin|average|ratio|percent|percentage|per share)\b|%")
STOP = set("the a an of in to and for was were is are by on at as with from that this which its their our it be or not what how much many "
           "did does do year years ended ending during total amount value respectively company group".split())


def clean(s):
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t\xa0]+", " ", str(s))).strip()


def digits(s):
    return re.sub(r"[^0-9]", "", str(s))


def letters(s):
    return re.sub(r"[^a-z]+", " ", str(s).lower()).strip()


def words(s):
    return [w for w in letters(s).split() if len(w) >= 4 and w not in STOP]


def lookups(doc):
    """Table-lookup questions of a report: (question, answer string, index of the one row that holds the value)."""
    T, out = doc["table"]["table"], []
    for q in doc["questions"]:
        a = q["answer"]
        if not (q["answer_type"] == "span" and q["answer_from"] == "table" and not q["derivation"] and isinstance(a, list) and len(a) == 1):
            continue
        a = clean(a[0])
        d = digits(a)
        if len(d) < 3 or re.fullmatch(r"(19|20)\d\d", a):
            continue
        hit = [i for i, row in enumerate(T) if i > 0 and any(digits(c) == d for c in row[1:])]
        if len(hit) != 1 or not words(T[hit[0]][0]):
            continue
        if not set(words(T[hit[0]][0])) & set(letters(q["question"]).split()):      # the question must be about that row
            continue
        out.append((q, a, hit[0]))
    return out


def rounded(d):
    """digit strings a text would use for the same value in a larger unit: 3,461 -> 346, 35, 3.5 -> '346', '35'."""
    v = int(d)
    out = set()
    for k in (2, 3):
        if len(d) > k:
            out.add(str(round(v / 10 ** (len(d) - k))))
    return out


def named_with_figure(label, ptxt):
    """a sentence that names the row and holds a figure (not a year): the text may give the value in other words."""
    lw = words(label)
    for s in re.split(r"(?<=[.;])\s+|\n", ptxt):
        if (letters(label) in letters(s) or (lw and all(w in letters(s).split() for w in lw))) and \
                any(len(digits(t)) >= 2 and not re.fullmatch(r"(19|20)\d\d", t.strip(".,")) for t in re.findall(r"\d[\d,.]*", s)):
            return True
    return False


def text_questions(doc, ptxt):
    out = []
    for q in doc["questions"]:
        a = q["answer"]
        if q["answer_type"] == "span" and q["answer_from"] == "text" and isinstance(a, list) and len(a) == 1 and len(clean(a[0])) >= 2 \
                and clean(a[0]) in ptxt:
            out.append((q, clean(a[0]), None))
    return out


def render(paras, table):
    return "\n".join(clean(p["text"]) for p in paras) + "\n\nTable:\n" + "\n".join(" | ".join(clean(c) for c in row) for row in table)


def candidates():
    d = json.load(open(DATA / "TATQA" / "tatqa_dataset_train.json")) + json.load(open(DATA / "TATQA" / "tatqa_dataset_dev.json"))
    used = {i["source"] for f in ("live_items_finance.json", "live_items_finance_reserve.json") for i in json.load(open(OUT / f))}
    d = sorted((x for x in d if x["table"]["uid"] not in used), key=lambda x: x["table"]["uid"])
    rng = random.Random(SEED)
    rng.shuffle(d)
    pairs, why = [], {}
    for doc in d:
        if len(pairs) == CAND:
            break
        T, paras = doc["table"]["table"], sorted(doc["paragraphs"], key=lambda x: x["order"])
        ptxt = " ".join(clean(p["text"]) for p in paras)
        L = lookups(doc)
        rng.shuffle(L)
        done = False
        for qb, ab, rb in L:
            label, d3 = clean(T[rb][0]), digits(ab)[:3]
            rest = [row for i, row in enumerate(T) if i != rb]
            ctx = render(paras, rest)
            bad = ("derived" if DERIVED.search(label.lower()) else
                   "value elsewhere" if digits(ab) in {digits(t) for t in re.findall(r"\d[\d,.]*", ctx)} else
                   "rounded in text" if any(digits(t).startswith(d3) or digits(t) in rounded(digits(ab)) for t in re.findall(r"\d[\d,.]*", ptxt)) else
                   "label twice" if any(letters(row[0]) == letters(label) for row in rest) else
                   "named with a figure" if named_with_figure(label, ptxt) else
                   "too long" if len(ctx.split()) > MAX_WORDS else
                   "no text" if len(ptxt.split()) < 20 else None)
            if bad:
                why[bad] = why.get(bad, 0) + 1
                continue
            A = [x for x in L if x[2] != rb] + text_questions(doc, ptxt)
            rng.shuffle(A)
            for qa, aa, ra in A:
                if ra is None:
                    ev = " ".join(clean(p["text"]) for p in paras if aa in clean(p["text"]))
                else:
                    ev = "\n".join(" | ".join(clean(c) for c in row) for row in T[:min(2, ra)]) + "\n" + " | ".join(clean(c) for c in T[ra])
                base = {"title": "TAT-QA", "context": ctx, "source": doc["table"]["uid"]}
                pairs.append([{**base, "qid": f"fin2-{qa['uid'][:10]}-a", "question": qa["question"].strip(), "answerable": True, "gold": [aa], "evidence": ev},
                              {**base, "qid": f"fin2-{qb['uid'][:10]}-u", "question": qb["question"].strip(), "answerable": False, "gold": [], "evidence": "",
                               "removed_row": " | ".join(clean(c) for c in T[rb]), "removed_value": ab}])
                done = True
                break
            if done:
                break
    D2.mkdir(exist_ok=True)
    (D2 / "finance2_candidates.json").write_text(json.dumps(pairs, indent=1))
    w = sorted(len(p[0]["context"].split()) for p in pairs)
    print(f"{len(pairs)} candidate pairs from {len(d)} unused reports; context words min {w[0]}, median {w[len(w) // 2]}, max {w[-1]}")
    print("rows rejected by the automatic checks:", why)
    print("sha256", hashlib.sha256((D2 / "finance2_candidates.json").read_bytes()).hexdigest())


def show(a, b):
    """For the blind check: the question, the removed row, what is left of the table, and the paragraphs. No model answer exists yet."""
    pairs = json.loads((D2 / "finance2_candidates.json").read_text())
    for i in range(int(a), min(int(b), len(pairs))):
        u = pairs[i][1]
        para, table = u["context"].split("\n\nTable:\n")
        key = set(words(u["removed_row"].split(" | ")[0])) | set(words(u["question"]))
        sents = [s for s in re.split(r"(?<=[.;])\s+|\n", para) if set(letters(s).split()) & key]
        rows = table.split("\n")
        print(f"[{i}] Q: {u['question']}\n  REMOVED: {u['removed_row'][:150]}\n  ROWS LEFT: " + " ; ".join(r.split(" | ")[0][:38] for r in rows if r.split(" | ")[0].strip())[:520])
        print("  TEXT: " + (" ".join(sents)[:620] if sents else "(no sentence shares a word with the row or the question)") + "\n")


def pool():
    pairs = json.loads((D2 / "finance2_candidates.json").read_text())
    chk = json.loads((D2 / "label_check.json").read_text())
    assert chk["candidates_sha256"] == hashlib.sha256((D2 / "finance2_candidates.json").read_bytes()).hexdigest()
    rej = {int(k) for k in chk["rejected"]}
    assert chk["checked_up_to"] <= len(pairs)
    keep = [p for i, p in enumerate(pairs[:chk["checked_up_to"]]) if i not in rej][:POOL]
    (OUT / "live_items_finance2_pool.json").write_text(json.dumps([x for p in keep for x in p], indent=1))
    print(f"{chk['checked_up_to']} checked, {len(rej)} rejected, {len(keep)} pairs in the pool")


def final():
    items = json.loads((OUT / "live_items_finance2_pool.json").read_text())
    ans = [json.loads(l) for l in open(OUT / "live_answers_finance2.jsonl")]
    val = {i["qid"]: digits(i["removed_value"]) for i in items if not i["answerable"]}
    worked = sorted({a["qid"] for a in ans if a["qid"] in val and val[a["qid"]] in {digits(t) for t in re.findall(r"\d[\d,.]*", a["answer"])}})
    drop = {i["source"] for i in items if i["qid"] in worked}
    keep = [i for i in items if i["source"] not in drop][:2 * N]                  # the first N pairs, or all of them if fewer are left
    assert len(keep) % 2 == 0 and sum(i["answerable"] for i in keep) == len(keep) // 2
    (OUT / "live_items_finance2.json").write_text(json.dumps(keep, indent=1))
    (D2 / "finance2_worked_out.json").write_text(json.dumps({"rule": "a model's answer states the removed value, so it could be worked out from what was left",
                                                             "dropped_questions": worked}, indent=1))
    print(f"{len(worked)} unanswerable questions dropped because an answer stated the removed value; {len(keep)} requests kept")
    print("sha256", hashlib.sha256((OUT / "live_items_finance2.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
