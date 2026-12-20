"""Model loading, prompt construction (identical to training) and streaming greedy decoding."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Iterator

import torch

from .retrieval import Retriever
from .settings import Settings
from .text import detect_language

BRANCH_LABEL = {"closedbook": "Closed-book", "rag": "With sources"}


@dataclass
class _Decode:
    max_new_tokens: int
    temperature: float = 0.0     # greedy
    top_k: int | None = None
    top_p: float | None = None
    no_repeat_ngram_size: int = 3
    seed: int | None = None


def _banned_ngram_tokens(generated: list[int], n: int) -> list[int]:
    if n < 2 or len(generated) < n - 1:
        return []
    prefix = tuple(generated[-(n - 1):])
    return [generated[i + n - 1] for i in range(len(generated) - n + 1)
            if tuple(generated[i:i + n - 1]) == prefix]


def _guard(logits: torch.Tensor, generated: list[int], n: int) -> torch.Tensor:
    banned = _banned_ngram_tokens(generated, n)
    if not banned:
        return logits
    logits = logits.clone()
    logits[torch.tensor(sorted(set(banned)), device=logits.device)] = float("-inf")
    return logits


class RealBackend:
    mock = False

    def __init__(self, settings: Settings):
        from jabarti_llm import GPT, ModelConfig, Tokenizer

        self.settings = settings
        self.device = torch.device(settings.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = Tokenizer.from_file()
        self.models: dict[str, torch.nn.Module] = {}
        for name, path in (("closedbook", settings.closedbook_ckpt), ("rag", settings.rag_ckpt)):
            if not path.is_file():
                continue
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            model = GPT(ModelConfig(**ckpt["model_config"]))
            model.load_state_dict(ckpt["model"])
            self.models[name] = model.to(self.device).eval()
        if not self.models:
            raise FileNotFoundError(
                f"No model checkpoints found under {settings.assets_dir}/models. "
                "Run: python app/scripts/download_assets.py")
        self.retriever = None
        if settings.chunks_path.is_file() and settings.embeddings_path.is_file():
            self.retriever = Retriever(settings)
        self._lock = threading.Lock()
        sample = next(iter(self.models.values()))
        self.params_m = round(sum(p.numel() for p in sample.parameters()) / 1e6, 1)

    # ------------------------------------------------------------------ info
    def health(self) -> dict:
        return {"ok": True, "mock": False, "device": str(self.device), "params_m": self.params_m,
                "models": {k: k in self.models for k in ("closedbook", "rag")},
                "retrieval": self.retriever is not None}

    # ------------------------------------------------------------- retrieval
    def retrieve(self, question: str) -> tuple[list[dict], float]:
        if self.retriever is None:
            raise RuntimeError("Retrieval files are missing; run app/scripts/download_assets.py")
        hits, ms = self.retriever.search(question, self.settings.top_k)
        for h in hits:
            h["text"] = self._clip(h.pop("full_text"))      # exactly what the model will see
            h["snippet"] = h["text"][:260]
        return hits, ms

    def _clip(self, text: str, limit: int | None = None) -> str:
        limit = limit or self.settings.chunk_tokens
        ids = self.tok.encode(text)
        return self.tok.decode(ids[:limit]) if len(ids) > limit else text

    # ---------------------------------------------------------------- prompt
    def build_prompt(self, branch: str, question: str, lang: str, chunks: list[dict]) -> str:
        if branch == "closedbook":
            return question
        for limit in (self.settings.chunk_tokens, 140, 100, 70):       # shrink if it would not fit
            body = "\n".join(f"[{i + 1}] {self._clip(c['text'], limit)}" for i, c in enumerate(chunks))
            prompt = (f"السياق:\n{body}\n\nالسؤال: {question}" if lang == "ar"
                      else f"Context:\n{body}\n\nQuestion: {question}")
            if len(self._prompt_ids(prompt, lang)) <= self.models["rag"].config.max_seq_len - 130:
                return prompt
        return prompt

    def _prompt_ids(self, prompt: str, lang: str) -> list[int]:
        from jabarti_llm import format_chat
        from jabarti_llm.data.chat import DEFAULT_SYSTEM
        ids, _ = format_chat(self.tok, prompt, system=DEFAULT_SYSTEM.get(lang, DEFAULT_SYSTEM["en"]))
        return ids

    # ------------------------------------------------------------ generation
    def run_branch(self, branch: str, question: str, lang: str, chunks: list[dict],
                   max_new_tokens: int, repeat_guard: bool) -> Iterator[dict]:
        from jabarti_llm.generation.sampling import sample

        if branch not in self.models:
            yield {"type": "error", "message": f"The {BRANCH_LABEL[branch]} model is not installed."}
            return
        model = self.models[branch]
        prompt = self.build_prompt(branch, question, lang, chunks)
        prompt_ids = self._prompt_ids(prompt, lang)
        yield {"type": "prompt", "which": branch, "text": prompt, "tokens": len(prompt_ids)}

        cfg = _Decode(max_new_tokens=max_new_tokens, no_repeat_ngram_size=3 if repeat_guard else 0)
        eos, limit = self.tok.EOS, model.config.max_seq_len
        generated: list[int] = []
        stopped = "length"
        started = time.perf_counter()
        with self._lock, torch.inference_mode():
            next_input = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            cache = None
            for _ in range(cfg.max_new_tokens):
                if len(prompt_ids) + len(generated) >= limit:
                    stopped = "context"
                    break
                logits, _, cache = model(next_input, kv_cache=cache, use_cache=True)
                step = _guard(logits[0, -1], generated, cfg.no_repeat_ngram_size)
                token = sample(step, cfg)
                if token == eos:
                    stopped = "eos"
                    break
                generated.append(token)
                yield {"type": "token", "which": branch, "n": len(generated),
                       "text": self.tok.decode(generated).strip()}
                next_input = torch.tensor([[token]], dtype=torch.long, device=self.device)
        seconds = time.perf_counter() - started
        yield {"type": "done", "which": branch, "tokens": len(generated), "seconds": round(seconds, 2),
               "tps": round(len(generated) / seconds, 1) if seconds > 0 else 0.0, "stopped": stopped}


def detect(question: str) -> str:
    return detect_language(question)
