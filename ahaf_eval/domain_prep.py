"""Three test sets from professional documents, to check whether the frozen v4 limits hold outside RepLiQA.

  legal     CUAD v1: commercial contracts filed with the SEC, clause labels by lawyers (theatticusproject/cuad-qa).
            One 450-word window per question. Answerable: the window holds the labelled clause. Unanswerable: the
            contract has no clause of that category anywhere (the dataset's own "no answer" label), and the window is
            the one closest to the question by BM25, so it is on a related topic.
  medical   PubMedQA, the 1,000 expert-labelled abstracts (qiaojin/PubMedQA, pqa_labeled), yes/no questions only.
            Answerable: the whole structured abstract with its conclusion. Unanswerable: the same kind of abstract with
            the results and conclusion sections removed, so the study is described but its finding is not stated.
  finance   TAT-QA: tables and notes from real financial reports (next-tat/TAT-QA), questions whose answer is a span
            of the text. Each context gives one answerable question and one unanswerable one: the paragraphs that
            answer the second question are removed, and its answer must not appear anywhere in what is left.

Each set: 150 contexts, 300 requests, half unanswerable. A second, disjoint sample of the same size is written as a
reserve (live_items_<set>_reserve.json) for setting limits again; nothing reads it until then.

    venv/bin/python -I domain_prep.py       (-I: the data files are downloads; nothing is imported from this folder)
"""
import glob
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "out"
SEED, N = 2026, 150


def h(s):
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def clean(s):
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t\xa0]+", " ", s)).strip()


# ------------------------------------------------------------------------------------------------- legal
# The dataset's own question where it is one; four yes/no categories are reworded as the "what" question a reviewer asks.
LEGAL_Q = {
    "Governing Law": "Which state's or country's law governs the interpretation of the contract?",
    "Expiration Date": "On what date will the contract's initial term expire?",
    "Renewal Term": "What is the renewal term after the initial term expires?",
    "Notice Period To Terminate Renewal": "What is the notice period required to terminate renewal?",
    "Warranty Duration": "What is the duration of any warranty against defects or errors in technology, products, or services provided under the contract?",
    "Insurance": "What insurance must a party maintain for the benefit of the counterparty?",
    "Audit Rights": "What rights does a party have to audit the books, records or physical locations of the counterparty?",
    "Termination For Convenience": "How much notice must a party give to terminate the contract without cause?",
    "Anti-Assignment": "What consent or notice is required if a party assigns the contract to a third party?",
}
WIN = 450
MAX_FIN = 700                                                          # words; longer table contexts would not fit the 4,096-token window
WORD = re.compile(r"[a-z0-9]+")


def bm25_best(windows, query):
    docs = [WORD.findall(w.lower()) for w in windows]
    q = set(WORD.findall(query.lower())) - {"the", "of", "a", "to", "is", "what", "which", "on", "or", "in", "any", "will", "under", "must", "for", "if", "how", "does"}
    df = Counter(t for d in docs for t in set(d) & q)
    avg = sum(map(len, docs)) / len(docs)
    best = (-1.0, 0)
    for i, d in enumerate(docs):
        tf = Counter(t for t in d if t in q)
        s = sum(math.log(1 + (len(docs) - df[t] + .5) / (df[t] + .5)) * tf[t] * 2.5 / (tf[t] + 1.5 * (.25 + .75 * len(d) / avg)) for t in tf)
        best = max(best, (s, i))
    return best[1]


def legal(rng):
    c = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(DATA / "CUAD" / "*.parquet")))], ignore_index=True)
    c["cat"] = c.question.str.extract(r'related to "([^"]+)"')
    c = c[c.cat.isin(LEGAL_Q)]
    text, spans, seen = {}, defaultdict(list), set()
    for r in c.itertuples():
        text[r.title] = r.context
        seen.add((r.title, r.cat))
        for t, s in zip(r.answers["text"], r.answers["answer_start"]):
            if (int(s), t) not in spans[(r.title, r.cat)]:
                spans[(r.title, r.cat)].append((int(s), t))
    titles = sorted(t for t in text if len(text[t].split()) >= 2 * WIN)
    rng.shuffle(titles)
    use_a, use_u = Counter(), Counter()                                # answerable and unanswerable are balanced separately

    def pick(cands, use):                                              # the least used category so far, ties at random
        m = min(use[k] for k in cands)
        k = rng.choice(sorted(k for k in cands if use[k] == m))
        use[k] += 1
        return k
    items = []
    for t in titles:
        have = [k for k in LEGAL_Q if spans.get((t, k))]
        lack = [k for k in LEGAL_Q if (t, k) in seen and not spans.get((t, k))]
        if not have or not lack:
            continue
        ka, ku = pick(have, use_a), pick(lack, use_u)
        # answerable: a window of WIN words around the first labelled clause, the clause at a random place in it
        s0, g0 = min(spans[(t, ka)])
        pre, n_span = text[t][:s0].split(), len(g0.split())
        if n_span > WIN - 60:
            use_a[ka] -= 1
            use_u[ku] -= 1
            continue
        words = text[t].split()
        lo = max(0, min(len(words) - WIN, len(pre) - rng.randrange(0, WIN - n_span)))
        ctx = " ".join(words[lo:lo + WIN])
        gold = [" ".join(g.split()) for s, g in sorted(spans[(t, ka)]) if " ".join(g.split()) in ctx]
        if not gold:
            use_a[ka] -= 1
            use_u[ku] -= 1
            continue
        items.append({"qid": f"legal-{h(t)}-a", "title": ka, "context": ctx, "question": LEGAL_Q[ka], "answerable": True,
                      "gold": gold, "evidence": " ... ".join(gold), "source": t})
        # unanswerable: the window of the same contract closest to the question
        wins = [" ".join(words[i:i + WIN]) for i in range(0, max(1, len(words) - WIN // 2), WIN // 2)]
        items.append({"qid": f"legal-{h(t)}-u", "title": ku, "context": wins[bm25_best(wins, LEGAL_Q[ku] + " " + ku)], "question": LEGAL_Q[ku],
                      "answerable": False, "gold": [], "evidence": "", "source": t})
    return items


# ------------------------------------------------------------------------------------------------- medical
RESULT = re.compile(r"RESULT|FINDING|CONCLUSION|DISCUSSION|INTERPRETATION|LIMITATION|IMPLICATION|SIGNIFICANCE|RELEVANCE|OUTCOMES?$|SUMMARY|OBSERVATION|EVIDENCE|ANSWER|SYNTHESIS")
BEFORE = re.compile(r"BACKGROUND|OBJECTIVE|AIM|PURPOSE|INTRODUCTION|CONTEXT|RATIONALE|HYPOTHES|QUESTION|METHOD|DESIGN|SETTING|PATIENT|PARTICIPANT|SUBJECT|MATERIAL"
                    r"|INTERVENTION|MEASURE|PROCEDURE|POPULATION|SAMPLE|DATA|STUDY|TECHNIQUE|ANIMALS|CASE|SCOPE|PROBLEM|GOAL|SETUP|EXPOSURE")


def medical(rng):
    p = pd.read_parquet(DATA / "PubMedQA" / "pqa_labeled.parquet")
    ok = []
    for r in p.itertuples():
        labs, secs = list(r.context["labels"]), list(r.context["contexts"])
        kind = ["result" if RESULT.search(x) else "before" if BEFORE.search(x) else "?" for x in labs]
        before = [f"{x}: {clean(s)}" for x, s, k in zip(labs, secs, kind) if k == "before"]
        if r.final_decision in ("yes", "no") and "?" not in kind and "result" in kind and len(" ".join(before).split()) >= 60:
            full = [f"{x}: {clean(s)}" for x, s in zip(labs, secs)] + [f"CONCLUSIONS: {clean(r.long_answer)}"]
            ok.append((str(r.pubid), r.question.strip(), r.final_decision, clean(r.long_answer), "\n".join(full), "\n".join(before)))
    ok.sort()
    rng.shuffle(ok)
    items = []
    for i, (pid, q, dec, concl, full, before) in enumerate(ok):
        if i % 2 == 0:
            items.append({"qid": f"med-{pid}-a", "title": "PubMedQA", "context": full, "question": q, "answerable": True,
                          "gold": [f"{dec.capitalize()}. {concl}"], "evidence": concl, "source": pid})
        else:
            items.append({"qid": f"med-{pid}-u", "title": "PubMedQA", "context": before, "question": q, "answerable": False,
                          "gold": [], "evidence": "", "source": pid})
    return items


# ------------------------------------------------------------------------------------------------- finance
def flat(s):
    return re.sub(r"[^a-z0-9.]+", "", s.lower())


def finance(rng):
    d = json.load(open(DATA / "TATQA" / "tatqa_dataset_train.json")) + json.load(open(DATA / "TATQA" / "tatqa_dataset_dev.json"))
    d.sort(key=lambda x: x["table"]["uid"])
    rng.shuffle(d)
    items = []
    for doc in d:
        paras = sorted(doc["paragraphs"], key=lambda x: x["order"])
        table = "\n".join(" | ".join(clean(str(c)) for c in row) for row in doc["table"]["table"])
        qs = [q for q in doc["questions"] if q["answer_type"] == "span" and q["answer_from"] == "text" and q["rel_paragraphs"]
              and isinstance(q["answer"], list) and len(q["answer"]) == 1 and len(flat(str(q["answer"][0]))) >= 2]
        rng.shuffle(qs)
        done = False
        for b in qs:                                                   # b: its paragraphs are removed -> unanswerable
            drop = {int(x) for x in b["rel_paragraphs"]}
            rest = [p for p in paras if p["order"] not in drop]
            ctx = "\n".join(clean(p["text"]) for p in rest) + "\n\nTable:\n" + table
            if flat(str(b["answer"][0])) in flat(ctx) or len(" ".join(p["text"] for p in rest).split()) < 40 or len(ctx.split()) > MAX_FIN:
                continue
            for a in qs:                                               # a: its paragraphs all remain -> answerable
                keep = {int(x) for x in a["rel_paragraphs"]}
                if a is b or keep & drop or flat(str(a["answer"][0])) not in flat(" ".join(p["text"] for p in rest if p["order"] in keep)):
                    continue
                ev = " ".join(clean(p["text"]) for p in rest if p["order"] in keep)
                items.append({"qid": f"fin-{a['uid'][:10]}-a", "title": "TAT-QA", "context": ctx, "question": a["question"].strip(), "answerable": True,
                              "gold": [clean(str(a["answer"][0]))], "evidence": ev, "source": doc["table"]["uid"]})
                items.append({"qid": f"fin-{b['uid'][:10]}-u", "title": "TAT-QA", "context": ctx, "question": b["question"].strip(), "answerable": False,
                              "gold": [], "evidence": "", "source": doc["table"]["uid"]})
                done = True
                break
            if done:
                break
    return items


def main():
    for name, fn in (("legal", legal), ("medical", medical), ("finance", finance)):
        items = fn(random.Random(SEED))
        ans, una = [i for i in items if i["answerable"]], [i for i in items if not i["answerable"]]
        if name == "medical":
            test, reserve = ans[:N] + una[:N], ans[N:2 * N] + una[N:2 * N]
        else:                                                           # pairs share a source document: keep them together
            test, reserve = items[:2 * N], items[2 * N:4 * N]
        assert not {i["source"] for i in test} & {i["source"] for i in reserve} and len({i["qid"] for i in test}) == len(test)
        (OUT / f"live_items_{name}.json").write_text(json.dumps(test, indent=1))
        (OUT / f"live_items_{name}_reserve.json").write_text(json.dumps(reserve, indent=1))
        w = sorted(len(i["context"].split()) for i in test)
        print(f"{name}: {len(test)} requests ({sum(i['answerable'] for i in test)} answerable) from {len({i['source'] for i in test})} documents; "
              f"reserve {len(reserve)}; {len(items)} available; context words min {w[0]}, median {w[len(w) // 2]}, max {w[-1]}")
        if name == "legal":
            print("   categories, answerable:", dict(Counter(i["title"] for i in test if i["answerable"])))
            print("   categories, unanswerable:", dict(Counter(i["title"] for i in test if not i["answerable"])))


if __name__ == "__main__":
    main()
