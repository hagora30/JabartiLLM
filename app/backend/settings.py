"""Runtime configuration for the Jabarti web app (all overridable with environment variables)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = REPO_ROOT / "app"


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(int(default))).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    mock: bool
    device: str | None
    assets_dir: Path
    closedbook_ckpt: Path
    rag_ckpt: Path
    chunks_path: Path
    embeddings_path: Path
    embedder: str
    results_path: Path
    examples_path: Path
    chunk_tokens: int = 180      # per-passage budget; must match how the RAG model was trained
    top_k: int = 3               # passages per question; must match training as well
    max_question_chars: int = 600


def load_settings(mock: bool | None = None) -> Settings:
    assets = Path(os.getenv("JABARTI_ASSETS", APP_DIR / "assets"))
    return Settings(
        mock=_flag("JABARTI_MOCK") if mock is None else mock,
        device=os.getenv("JABARTI_DEVICE") or None,
        assets_dir=assets,
        closedbook_ckpt=Path(os.getenv("JABARTI_CLOSEDBOOK", assets / "models" / "closedbook.pt")),
        rag_ckpt=Path(os.getenv("JABARTI_RAG", assets / "models" / "rag.pt")),
        chunks_path=Path(os.getenv("JABARTI_CHUNKS", assets / "retrieval" / "chunks.parquet")),
        embeddings_path=Path(os.getenv(
            "JABARTI_EMBEDDINGS", assets / "retrieval" / "multilingual-e5-small_corpus.npy")),
        embedder=os.getenv("JABARTI_EMBEDDER", "intfloat/multilingual-e5-small"),
        results_path=REPO_ROOT / "docs" / "results.json",
        examples_path=APP_DIR / "backend" / "data" / "examples.json",
    )
