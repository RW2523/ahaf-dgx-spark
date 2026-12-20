"""Search corpus for the retrieval test: every document of RepLiQA split 3 (3,591 invented documents, 17 topics), cut
into passages of 150 words with 30 words of overlap, and one Nemotron 3.5 Embed 1B vector per passage.

    venv_dec/bin/python rag_index.py     -> out/next/rag_passages.json, out/next/rag_vectors.npy
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
from ahaf import split_passages                                  # noqa: E402
from rag_models import embedder                                  # noqa: E402

OUT = HERE / "out" / "next"


def main():
    d = json.loads((OUT / "rag_docs.json").read_text())          # every document of repliqa_3.parquet: doc_id, text
    ps = [p for r in d for p in split_passages(r["doc_id"], r["text"])]
    (OUT / "rag_passages.json").write_text(json.dumps([{"pid": p.pid, "doc_id": p.doc_id, "text": p.text} for p in ps]))
    print(len(d), "documents,", len(ps), "passages", flush=True)
    emb, _ = embedder()
    part, vp, t0 = OUT / "rag_vectors.part.npy", [], time.time()
    if part.exists():
        vp = list(np.load(part))
    for i in range(len(vp), len(ps)):
        vp.extend(emb([ps[i].text]))
        if (i + 1) % 2000 == 0:
            np.save(part, np.asarray(vp, dtype="float32"))
            print(f"  {i + 1} vectors, {time.time() - t0:.0f}s", flush=True)
    np.save(OUT / "rag_vectors.npy", np.asarray(vp, dtype="float32"))
    part.unlink(missing_ok=True)
    print("done", np.asarray(vp).shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
