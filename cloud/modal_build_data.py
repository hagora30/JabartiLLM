"""Build train.bin / eval.bin / meta.json on Modal (no local upload needed).

Run from the repo root:   modal run cloud/modal_build_data.py
Output lands in the Modal volume 'jabarti-data', which modal_pretrain.py reads.
"""
import shutil
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]   # repository root
# Set this to YOUR local version (run: pip show tokenizers). The newest release
# on PyPI removed Tokenizer.encode_batch, which jabarti_llm/tokenizer.py calls.
TOKENIZERS_PIN = "tokenizers==0.23.3"

app = modal.App("jabarti-build-data")
data_vol = modal.Volume.from_name("jabarti-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy", "pandas", "pyarrow", TOKENIZERS_PIN, "huggingface_hub",
                 "datasets", "trackio", "tqdm")
    .env({"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(str(HERE / "jabarti_llm"), "/workspace/jabarti_llm")
    .add_local_dir(str(HERE / "scripts" / "build-tokenizer"),
                   "/workspace/scripts/build-tokenizer",
                   ignore=["output/**", "**/__pycache__/**"])
)


@app.function(image=image, cpu=8, memory=24576, timeout=3 * 3600,
              volumes={"/data": data_vol})
def build():
    cwd = "/workspace/scripts/build-tokenizer"
    subprocess.run(["python", "pack_corpus.py"], cwd=cwd, check=True)
    out = Path(cwd) / "output"
    for name in ("train.bin", "eval.bin", "meta.json"):
        shutil.copy(out / name, f"/data/{name}")
        print(f"copied {name}: {(out / name).stat().st_size / 1e6:.1f} MB")
    data_vol.commit()
    print((out / "meta.json").read_text())


@app.local_entrypoint()
def main():
    build.remote()