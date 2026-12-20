"""NVIDIA Nemotron 3.5 Embed 1B and Rerank 1B as plain functions for ahaf.retrieval (run with venv_dec/bin/python).

    embedder() -> (embed_passages(texts), embed_queries(texts))      2048-dimensional, normalised
    reranker() -> rerank(query, passages) -> scores                  higher = more relevant
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_MODULES_CACHE", str(HERE / "models" / "hf_modules"))

import torch                                                    # noqa: E402
import torch.nn.functional as F                                 # noqa: E402
from transformers import AutoModel, AutoModelForSequenceClassification, AutoProcessor   # noqa: E402

DEV = "cuda:0"


def embedder(path=HERE / "models" / "nemotron_embed_1b"):
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.bfloat16, device_map={"": DEV}, attn_implementation="sdpa").eval()

    def one(prefix, text):
        inp = proc.apply_chat_template([{"role": "system", "content": prefix}, {"role": "user", "content": [{"type": "text", "text": text}]}],
                                       tokenize=True, return_dict=True, return_tensors="pt").to(DEV)
        with torch.inference_mode():
            h = model(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1)
            return F.normalize(((h * mask).sum(1) / mask.sum(1)).float(), dim=-1)[0].cpu().numpy()
    return (lambda texts: [one("passage:", t) for t in texts]), (lambda texts: [one("query:", t) for t in texts])


def reranker(path=HERE / "models" / "nemotron_rerank_1b"):
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": DEV},
                                                               attn_implementation="sdpa").eval()

    def rerank(query, passages, batch=32):       # batches give the same scores as single pairs (difference under 0.003)
        out = []
        for i in range(0, len(passages), batch):
            conv = [[{"role": "query", "content": [{"type": "text", "text": query}]}, {"role": "document", "content": [{"type": "text", "text": p}]}]
                    for p in passages[i:i + batch]]
            inp = proc.apply_chat_template(conv, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt",
                                           processor_kwargs={"padding": True}).to(DEV)
            with torch.inference_mode():
                out += [float(x) for x in model(**inp).logits.float().reshape(-1)]
        return out
    return rerank
