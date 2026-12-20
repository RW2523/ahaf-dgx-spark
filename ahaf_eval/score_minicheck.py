"""Score (context, answer) pairs with MiniCheck (flan-t5-large) on the GPU and cache risk = 1 - P(supported).

This is the same call the authors' plug-in `ahaf.detectors.minicheck_scorer` makes (whole answer as one claim),
done in batches and cached so the unmodified AHAF experiment scripts can reuse the scores.

    venv/bin/python score_minicheck.py ragtruth --train-sample 3000
    venv/bin/python score_minicheck.py pairs <in.jsonl> <out.json>      # lines: {"context":..., "answer":...}
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "ahaf_src" / "ahaf_multiagent"
sys.path.insert(0, str(PKG))


_MC = None


def key(context: str, answer: str) -> str:
    return hashlib.sha1((context + "\x00" + answer).encode("utf-8")).hexdigest()


def score_pairs(pairs, cache_path: Path, sentence_level: bool = False, chunk: int = 64):
    from minicheck.minicheck import MiniCheck
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [(c, a) for c, a in pairs if key(c, a) not in cache]
    # unique, longest contexts first so memory problems show up at once
    seen, uniq = set(), []
    for c, a in todo:
        k = key(c, a)
        if k not in seen:
            seen.add(k)
            uniq.append((c, a))
    uniq.sort(key=lambda p: -len(p[0]))
    print(f"{len(pairs)} pairs, {len(cache)} cached, {len(uniq)} to score", flush=True)
    if not uniq:
        return cache
    global _MC
    if _MC is None:
        _MC = MiniCheck(model_name="flan-t5-large", cache_dir=str(HERE / "models"))
    mc = _MC
    t0 = time.time()
    for i in range(0, len(uniq), chunk):
        part = uniq[i:i + chunk]
        _, prob, _, _ = mc.score(docs=[c for c, _ in part], claims=[a for _, a in part])
        for (c, a), p in zip(part, prob):
            cache[key(c, a)] = 1.0 - float(p)
        if (i // chunk) % 5 == 0 or i + chunk >= len(uniq):
            cache_path.write_text(json.dumps(cache))
            done = i + len(part)
            el = time.time() - t0
            print(f"  {done}/{len(uniq)}  {el:.0f}s  {el / done * 1000:.0f} ms/pair  eta {el / done * (len(uniq) - done) / 60:.1f} min",
                  flush=True)
    cache_path.write_text(json.dumps(cache))
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ragtruth", "pairs"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--train-sample", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.mode == "ragtruth":
        from experiments.ragtruth import run_ragtruth as rr
        rows = rr.load(HERE / "data" / "RAGTruth" / "dataset")
        test = [r for r in rows if r["split"] == "test"]
        train = [r for r in rows if r["split"] == "train"]
        # sample whole sources so every model's answer to a sampled source is kept
        srcs = sorted({r["source_id"] for r in train})
        random.Random(0).shuffle(srcs)
        keep, n = set(), 0
        per_src = {}
        for r in train:
            per_src.setdefault(r["source_id"], []).append(r)
        for s in srcs:
            if n >= a.train_sample:
                break
            keep.add(s)
            n += len(per_src[s])
        sub = [r for r in train if r["source_id"] in keep]
        (HERE / "out").mkdir(exist_ok=True)
        (HERE / "out" / "ragtruth_subset_ids.json").write_text(json.dumps(
            {"test": [r["id"] for r in test], "train": [r["id"] for r in sub]}))
        use = test + sub
        if a.limit:
            use = use[:a.limit]
        print(f"test {len(test)}, train sample {len(sub)} of {len(train)}", flush=True)
        ids = {r["id"] for r in use}
        for part in (test, sub):                      # test first, so a partial run still covers the whole test split
            score_pairs([(r["context"], r["response"]) for r in part if r["id"] in ids],
                        HERE / "out" / "minicheck_cache.json")
    else:
        src, out = Path(a.args[0]), Path(a.args[1])
        pairs = [(d["context"], d["answer"]) for d in map(json.loads, src.read_text().splitlines())]
        score_pairs(pairs, out)


if __name__ == "__main__":
    main()
