"""Upload the real pretrain_final.pt from the Modal volume to HF (CPU only, cents).

    modal run cloud/modal_upload_final.py
"""
from pathlib import Path

import modal

app = modal.App("jabarti-upload-final")
ckpt_vol = modal.Volume.from_name("jabarti-pretrain-ckpt")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("huggingface_hub", "numpy")
)


@app.function(image=image, cpu=2, memory=8192, timeout=1800,
              volumes={"/ckpt": ckpt_vol},
              secrets=[modal.Secret.from_name("huggingface-secret-2")])
def fix(tag: str, hf_repo: str, min_step: int):
    import torch
    from huggingface_hub import HfApi

    p = Path(f"/ckpt/{tag}/pretrain_final.pt")
    print("files on volume:", sorted(x.name for x in p.parent.glob("*.pt")))
    ck = torch.load(p, map_location="cpu", weights_only=False)
    step = ck["step"]
    print(f"volume pretrain_final.pt is at step {step}")
    if step < min_step:
        print(f"REFUSING to upload: step {step} < {min_step} (stale file)")
        return
    HfApi().upload_file(path_or_fileobj=str(p),
                        path_in_repo=f"checkpoints/{tag}/pretrain_final.pt",
                        repo_id=hf_repo, repo_type="model")
    print("uploaded real pretrain_final.pt to HF")


@app.local_entrypoint()
def main(tag: str = "jabarti-512x8-v2",
         hf_repo: str = "hagora-30/Building-LLM-Pretraining-Checkpoints",
         min_step: int = 12000):
    fix.remote(tag, hf_repo, min_step)