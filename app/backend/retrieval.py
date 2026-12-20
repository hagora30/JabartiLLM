"""Dense retrieval over the pre-embedded Egypt-domain corpus (multilingual-e5-small)."""
from __future__ import annotations

import time

import numpy as np

from .settings import Settings
from .text import norm_ar


class Retriever:
    def __init__(self, settings: Settings):
        import pandas as pd

        self.settings = settings
        frame = pd.read_parquet(settings.chunks_path, columns=["article_id", "record_id", "language", "split", "text"])
        self.chunks = frame.to_dict("records")
        self.emb = np.load(settings.embeddings_path).astype(np.float32)
        if len(self.chunks) != len(self.emb):
            raise ValueError(f"chunks ({len(self.chunks)}) and embeddings ({len(self.emb)}) are misaligned")
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:                      # lazy: keeps start-up fast
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.settings.embedder, device="cpu")
        return self._encoder

    def search(self, question: str, k: int) -> tuple[list[dict], float]:
        started = time.perf_counter()
        query = self.encoder.encode(["query: " + norm_ar(question)], normalize_embeddings=True)[0]
        scores = self.emb @ query
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        hits = []
        for rank, idx in enumerate(top, 1):
            row = self.chunks[int(idx)]
            hits.append({"rank": rank, "score": round(float(scores[idx]), 4), "record_id": row["record_id"],
                         "article_id": row["article_id"], "language": row["language"], "split": row["split"],
                         "full_text": row["text"]})
        return hits, (time.perf_counter() - started) * 1000
