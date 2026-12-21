"""Fetch everything the web app needs into app/assets/ (git-ignored).

  models/closedbook.pt, models/rag.pt   <- Hugging Face model repo (private: log in or set HF_TOKEN)
  retrieval/chunks.parquet, *.npy       <- the Modal volume 'jabarti-rag' written by modal_rag_retrieval.py

Usage:  python app/scripts/download_assets.py [--skip-retrieval]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
HF_REPO = "hagora-30/jabarti-finetune-lora-v2"
MODELS = {"closedbook": "rag-exp/closedbook/finetune_chat_lora_final.pt",
          "rag": "rag-exp/rag/finetune_chat_lora_final.pt"}
VOLUME = "jabarti-rag"
RETRIEVAL = ("chunks.parquet", "multilingual-e5-small_corpus.npy")


def fetch_models() -> None:
    from huggingface_hub import hf_hub_download

    (ASSETS / "models").mkdir(parents=True, exist_ok=True)
    for name, remote in MODELS.items():
        target = ASSETS / "models" / f"{name}.pt"
        if target.exists():
            print(f"= {target.name} already present")
            continue
        print(f"- downloading {remote} ...")
        shutil.copy(hf_hub_download(HF_REPO, remote, repo_type="model"), target)
        print(f"  saved {target} ({target.stat().st_size / 1e6:.0f} MB)")


def fetch_retrieval() -> None:
    (ASSETS / "retrieval").mkdir(parents=True, exist_ok=True)
    if shutil.which("modal") is None:
        sys.exit("The Modal CLI is needed for the retrieval files: pip install modal && modal setup "
                 "(use the account that owns the volume), or copy the two files into app/assets/retrieval/ by hand.")
    for name in RETRIEVAL:
        target = ASSETS / "retrieval" / name
        if target.exists():
            print(f"= {name} already present")
            continue
        print(f"- modal volume get {VOLUME} {name}")
        subprocess.run(["modal", "volume", "get", VOLUME, name, str(target)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-retrieval", action="store_true", help="models only (closed-book mode still works)")
    args = parser.parse_args()
    fetch_models()
    if not args.skip_retrieval:
        fetch_retrieval()
    print("done. Start the app with:  python -m app")
