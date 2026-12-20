import modal
import shutil
import sys
from pathlib import Path
import subprocess
app = modal.App("jabarti-finetune-setup")

VOLUME_NAME = "jabarti-finetune"
REMOTE_ROOT = "/workspace"

volume = modal.Volume.from_name(VOLUME_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "numpy",
        "tokenizers>=0.15",
        "pandas>=2.0",
        "pyarrow>=25.0.1",
        "tqdm>=4.66",
        "datasets>=5.0.1",
        "huggingface-hub>=1.27.0",
        "trackio>=0.34.0",
        "fastparquet>=2026.5.0",
    )
    .add_local_dir(
        "jabarti_llm",
        "/workspace/jabarti_llm",
    )
    .add_local_file(
        "run_finetune_lora.py",
        "/workspace/run_finetune_lora.py",
    )
    .add_local_file(
        "scripts/build-tokenizer/output/ft_train_filtered.parquet",
        "/workspace/scripts/build-tokenizer/output/ft_train_filtered.parquet",
    )
    .add_local_file(
        "scripts/build-tokenizer/output/ft_eval_filtered.parquet",
        "/workspace/scripts/build-tokenizer/output/ft_eval_filtered.parquet",
    )
)


@app.function(
    image=image,
    volumes={"/workspace/checkpoints": volume},
    timeout=3600,
)
def prepare_environment():

    import pandas as pd
    from tokenizers import Tokenizer
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, REMOTE_ROOT)

    print("=" * 50)
    print("JABARTI LLM - ENVIRONMENT PREPARATION")
    print("=" * 50)

    # 1. Check tokenizer
    tokenizer_path = Path(
        "/workspace/jabarti_llm/assets/tokenizer.json"
    )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    print("\nTokenizer:")
    print("Vocab size:", tokenizer.get_vocab_size())

    assert tokenizer.get_vocab_size() == 32000

    # 2. Check training datasets
    train_path = Path(
        "/workspace/scripts/build-tokenizer/output/ft_train_filtered.parquet"
    )

    eval_path = Path(
        "/workspace/scripts/build-tokenizer/output/ft_eval_filtered.parquet"
    )

    train_df = pd.read_parquet(train_path)
    eval_df = pd.read_parquet(eval_path)

    print("\nDatasets:")
    print("Train rows:", len(train_df))
    print("Eval rows:", len(eval_df))
    print("Train columns:", train_df.columns.tolist())

    # 3. Download pretrained checkpoint
    print("\nDownloading pretrained checkpoint...")

    downloaded_path = hf_hub_download(
        repo_id="hagora-30/Building-LLM-Pretraining-Checkpoints",
        filename="checkpoints/jabarti-512x8/pretrain_final.pt",
    )

    checkpoint_path = Path(
        "/workspace/checkpoints/pretrain_final.pt"
    )

    if not checkpoint_path.exists():
        shutil.copy2(downloaded_path, checkpoint_path)

    print("Checkpoint:", checkpoint_path)
    print(
        "Checkpoint size:",
        round(checkpoint_path.stat().st_size / 1024**2, 2),
        "MB",
    )

    # 4. Persist checkpoint
    volume.commit()

    print("\nVolume committed successfully!")

    print("\nEnvironment preparation completed.")

@app.function(
    image=image,
    volumes={"/workspace/checkpoints": volume},
    timeout=900,
    memory=8192,
)
def validate_checkpoint():
    import torch
    import sys
    from pathlib import Path

    sys.path.insert(0, REMOTE_ROOT)

    from jabarti_llm import GPT
    from jabarti_llm.training import (
        model_config_from_checkpoint,
        load_checkpoint,
    )

    checkpoint_path = Path("/workspace/checkpoints/pretrain_final.pt")

    print("=" * 50)
    print("CHECKPOINT VALIDATION")
    print("=" * 50)

    assert checkpoint_path.exists(), "Checkpoint not found!"

    print("Checkpoint size:",
          round(checkpoint_path.stat().st_size / 1024**2, 2), "MB")

    print("\nLoading model config...")
    model_config = model_config_from_checkpoint(checkpoint_path)

    print("Model config:")
    print(model_config)

    print("\nBuilding model...")
    model = GPT(model_config)

    print("\nLoading checkpoint weights...")
    step = load_checkpoint(checkpoint_path, model)

    total_params = sum(p.numel() for p in model.parameters())

    print("\nValidation successful!")
    print("Pretraining step:", step)
    print("Total parameters:", f"{total_params:,}")
    print("CUDA available:", torch.cuda.is_available())
@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/workspace/checkpoints": volume},
    timeout=86400,
    memory=32768,
)
def run_finetune_final():
    import os
    import sys

    os.chdir(REMOTE_ROOT)

    print("=" * 50)
    print("JABARTI LLM - FINE-TUNING FINAL")
    print("=" * 50)

    import torch

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )

    command = [
    sys.executable,
    "run_finetune_lora.py",
    "--resume", "/workspace/checkpoints/pretrain_final.pt",
    "--epochs", "100",
    "--batch-size", "56",
    "--accumulation-steps", "4",
    "--lr", "2e-5",
    "--warmup", "100",
    "--lora-r", "256",
    "--lora-alpha", "512",
    "--print-every", "100",
    "--sample-every", "500",
    "--shuffle-seed", "42",
    "--shuffle",
    "--checkpoint-dir", "/workspace/checkpoints/jabarti-512x8-lora",
    "--save-every", "2000",
]

    print("\nStarting fine-tuning...")
    print("Command:", " ".join(command))

    try:
        subprocess.run(command, check=True)
        print("\nFine-tuning test completed successfully!")

    finally:
        volume.commit()
        print("Volume committed.")

@app.local_entrypoint()
def main():
    run_finetune_final.remote()