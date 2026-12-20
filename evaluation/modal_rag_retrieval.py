import collections
import re
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]   # repository root


def _results(name):
    """results/<name>/ (created on demand)."""
    folder = HERE / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
REPO = "bakrianoo/jabarti-llm-dataset"

app = modal.App("jabarti-rag-retrieval")
vol = modal.Volume.from_name("jabarti-rag", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "sentence-transformers", "datasets", "pandas", "pyarrow", "numpy")

DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")


def norm_ar(t):
    t = DIAC.sub("", str(t))
    t = re.sub("[أإآٱ]", "ا", t)
    return t.replace("ى", "ي")


@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=4, memory=24576,
              timeout=3600, volumes={"/rag": vol})
def run(model_name: str, max_len: int = 384, batch_size: int = 128):
    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    chunks = []
    for split in ("phase2_train", "phase2_eval"):
        for r in load_dataset(REPO, "pretrain", split=split, streaming=True):
            chunks.append({"article_id": str(r["article_id"]), "record_id": r["record_id"],
                           "language": r["language"], "split": split, "text": r["text"]})
    print(f"corpus: {len(chunks)} chunks")
    by_article = collections.defaultdict(set)
    for i, c in enumerate(chunks):
        by_article[c["article_id"]].add(i)
    chunk_article = [c["article_id"] for c in chunks]

    ft = {s: load_dataset(REPO, "finetune", split=s).to_pandas() for s in ("train", "eval")}
    out = []
    for s, df in ft.items():
        cov = df["source_article_id"].astype(str).isin(by_article.keys())
        out.append(f"coverage [{s}]: {cov.mean()*100:.1f}% of {len(df)} Q&A rows have gold chunks")
    # The provided eval Q&A has no gold chunks (its articles are in none of the phase2 splits),
    # so measure retrieval on a random sample of TRAIN Q&A. The retriever is not trained,
    # so this is a fair retrieval-only test.
    ev = ft["train"].copy()
    ev["gold"] = ev["source_article_id"].astype(str)
    ev = ev[ev["gold"].isin(by_article.keys())]
    ev = ev.sample(min(6000, len(ev)), random_state=0).reset_index(drop=True)

    model = SentenceTransformer(model_name, device="cuda")
    model.max_seq_length = max_len
    model.half()
    emb = model.encode(["passage: " + norm_ar(c["text"]) for c in chunks], batch_size=batch_size,
                       normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
    q = model.encode(["query: " + norm_ar(x) for x in ev["question"]], batch_size=batch_size,
                     normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)

    ranks = []
    for s in range(0, len(q), 256):
        top = (q[s:s + 256] @ emb.T).topk(10, dim=1).indices.cpu().tolist()
        for k, row in enumerate(top):
            gold = ev["gold"].iloc[s + k]
            pos = next((p + 1 for p, ci in enumerate(row) if chunk_article[ci] == gold), 99)
            ranks.append(pos)
    ev["rank"] = ranks

    def table(col):
        lines = [f"| {col} | rows | R@1 | R@3 | R@5 | R@10 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        groups = [("ALL", ev)] if col == "ALL" else list(ev.groupby(col))
        for name, g in groups:
            r = g["rank"]
            lines.append(f"| {name} | {len(g)} | " + " | ".join(
                f"{100*(r <= k).mean():.1f}" for k in (1, 3, 5, 10)) + " |")
        return "\n".join(lines)

    out += [f"model: {model_name}; sampled train rows with gold chunks: {len(ev)}", "",
            table("ALL"), "", table("language"), "", table("type"), "", table("difficulty")]
    np.save(f"/rag/{model_name.split('/')[-1]}_corpus.npy", emb.cpu().numpy())
    pd.DataFrame(chunks).to_parquet("/rag/chunks.parquet")
    vol.commit()
    return "\n".join(out)


@app.local_entrypoint()
def main(model: str = "intfloat/multilingual-e5-small"):
    text = run.remote(model)
    print(text)
    (_results("rag") / "rag_retrieval.txt").write_text(text, encoding="utf-8")