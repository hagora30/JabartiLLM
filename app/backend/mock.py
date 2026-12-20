"""Placeholder backend for UI development. It never loads a model and says so loudly."""
from __future__ import annotations

import time
from typing import Iterator

_WORDS = "MOCK MODE placeholder output generated to exercise the interface not produced by the Jabarti model".split()


class MockBackend:
    mock = True

    def health(self) -> dict:
        return {"ok": True, "mock": True, "device": "none", "params_m": 0.0,
                "models": {"closedbook": True, "rag": True}, "retrieval": True}

    def retrieve(self, question: str) -> tuple[list[dict], float]:
        chunks = []
        for i, score in enumerate((0.86, 0.81, 0.77), 1):
            text = f"[MOCK passage {i}] Placeholder text used only to test the layout. It is not a real retrieved passage. " * 3
            chunks.append({"rank": i, "score": score, "record_id": f"mock.record_{i:03d}", "article_id": f"mock#{i}",
                           "language": "en", "split": "mock", "text": text, "snippet": text[:260]})
        return chunks, 12.0

    def run_branch(self, branch: str, question: str, lang: str, chunks: list[dict],
                   max_new_tokens: int, repeat_guard: bool) -> Iterator[dict]:
        prompt = question if branch == "closedbook" else "[MOCK PROMPT]\n" + question
        yield {"type": "prompt", "which": branch, "text": prompt, "tokens": 42}
        started, out = time.perf_counter(), []
        for i in range(min(max_new_tokens, 22)):
            out.append(_WORDS[i % len(_WORDS)])
            time.sleep(0.03)
            yield {"type": "token", "which": branch, "n": i + 1, "text": " ".join(out)}
        seconds = time.perf_counter() - started
        yield {"type": "done", "which": branch, "tokens": len(out), "seconds": round(seconds, 2),
               "tps": round(len(out) / seconds, 1), "stopped": "eos"}
