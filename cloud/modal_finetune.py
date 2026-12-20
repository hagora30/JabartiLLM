"""LoRA fine-tune (and rank ablation) on Modal, starting from the new pretrain_final.pt on HF.

One-time, on the NEW Modal account:
    modal setup
    modal secret create huggingface-secret HF_TOKEN=<your HF write token>

Then, from the repo root:
    modal run cloud/modal_finetune.py --benchmark --ranks 64     # ~$0.3, prints time/cost
    modal run cloud/modal_finetune.py --ranks 64                 # single run
    modal run cloud/modal_finetune.py --ranks 8,16,64            # ablation, runs in parallel
"""
import math
import os
import re
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]   # repository root
GPU = os.environ.get("JABARTI_GPU", "A100-40GB")
GPU_RATE = {"L40S": 0.000542, "A100-40GB": 0.000583, "A100-80GB": 0.000694, "H100": 0.001097}
EXTRA_RATE = 0.00008
TOKENIZERS_PIN = "tokenizers==0.23.3"

BASE_REPO = "hagora-30/Building-LLM-Pretraining-Checkpoints"
BASE_FILE = "checkpoints/jabarti-512x8-v2/pretrain_final.pt"

app = modal.App("jabarti-finetune-v2")
vol = modal.Volume.from_name("jabarti-ft-v2", create_if_missing=True)

OUT = "scripts/build-tokenizer/output"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pandas", "pyarrow", "fastparquet", TOKENIZERS_PIN,
                 "huggingface_hub", "trackio", "tqdm", "datasets")
    .env({"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(str(HERE / "jabarti_llm"), "/workspace/jabarti_llm")
    .add_local_file(str(HERE / "train" / "run_finetune_lora.py"), "/workspace/run_finetune_lora.py")
    .add_local_file(str(HERE / OUT / "ft_train_filtered.parquet"), f"/workspace/{OUT}/ft_train_filtered.parquet")
    .add_local_file(str(HERE / OUT / "ft_eval_filtered.parquet"), f"/workspace/{OUT}/ft_eval_filtered.parquet")
)

LAUNCHER = """
import runpy, sys, torch
torch.set_float32_matmul_precision("high")
sys.argv = ["run_finetune_lora.py"] + sys.argv[1:]
runpy.run_path("run_finetune_lora.py", run_name="__main__")
"""


@app.function(image=image, gpu=GPU, cpu=2, memory=12288, timeout=6 * 3600,
              volumes={"/ckpt": vol},
              secrets=[modal.Secret.from_name("huggingface-secret")])
def finetune(r: int, alpha: int, lr: float, epochs: float, micro_batch: int,
             accum: int, tag: str, hf_repo: str, budget: float, rate: float,
             benchmark: bool):
    from huggingface_hub import HfApi, hf_hub_download

    base = hf_hub_download(BASE_REPO, BASE_FILE, repo_type="model", local_dir="/tmp/base")
    import torch
    base_step = torch.load(base, map_location="cpu", weights_only=False)["step"]
    print(f"[{tag}] base checkpoint is at pretraining step {base_step}")
    if base_step < 12000:
        raise RuntimeError(f"Base checkpoint is stale (step {base_step}); expected ~12712")
    out = Path(f"/ckpt/{tag}" + ("-bench" if benchmark else ""))
    out.mkdir(parents=True, exist_ok=True)
    Path("/workspace/launch.py").write_text(LAUNCHER)

    cmd = ["python", "/workspace/launch.py", "--resume", base,
           "--epochs", str(epochs), "--batch-size", str(micro_batch),
           "--accumulation-steps", str(accum), "--lr", str(lr), "--warmup", "100",
           "--lora-r", str(r), "--lora-alpha", str(alpha), "--shuffle-seed", "42",
           "--print-every", "50", "--eval-every", "100", "--eval-batches", "1000",
           "--sample-every", "500", "--save-every", "0",
           "--checkpoint-dir", str(out)]
    if benchmark:
        cmd += ["--steps", "20", "--warmup", "5", "--eval-every", "10",
                "--eval-batches", "5", "--sample-every", "10"]

    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd="/workspace", stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        if "%|" in line:
            continue
        print(f"[{tag}] {line}", end="")
        lines.append(line)
        if (time.time() - t0) * rate > budget:
            print(f"[{tag}] BUDGET GUARD hit; stopping")
            proc.terminate()
            break
    proc.wait()
    text = "".join(lines)
    (out / "finetune.log").write_text(text, encoding="utf-8")

    evals = [(int(a), float(b)) for a, b in
             re.findall(r"step\s+(\d+)\s+eval_loss\s+([\d.]+)", text)]
    res = {"tag": tag, "r": r, "exit": proc.returncode,
           "evals": evals, "cost": round((time.time() - t0) * rate, 2)}

    if benchmark:
        d = re.search(r"done: (\d+) steps in ([\d.]+)s", text)
        pairs = re.search(r"([\d,]+) question/answer pairs", text)
        if d and pairs:
            per = float(d[2]) / int(d[1])
            steps = math.ceil(int(pairs[1].replace(",", "")) / (micro_batch * accum)) * epochs
            res["bench"] = (f"{per:.2f} s/step; ~{int(steps)} steps -> "
                            f"~${steps * per * rate:.2f} per run (pessimistic: includes eval+sample)")
        return res

    final = out / "finetune_chat_lora_final.pt"
    vol.commit()
    if final.exists():
        api = HfApi()
        api.create_repo(hf_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(final), path_in_repo=f"{tag}/finetune_chat_lora_final.pt",
                        repo_id=hf_repo, repo_type="model")
        api.upload_file(path_or_fileobj=str(out / "finetune.log"), path_in_repo=f"{tag}/finetune.log",
                        repo_id=hf_repo, repo_type="model")
        res["uploaded"] = True
    return res


@app.local_entrypoint()
def main(ranks: str = "64", epochs: float = 6.0, lr: float = 2e-4,
         micro_batch: int = 28, accum: int = 8, budget: float = 4.0,
         hf_repo: str = "hagora-30/jabarti-finetune-lora-v2", benchmark: bool = False):
    rate = GPU_RATE[GPU] + EXTRA_RATE
    jobs = []
    for r in [int(x) for x in ranks.split(",")]:
        jobs.append((r, 2 * r, lr, epochs, micro_batch, accum, f"r{r}-ep{epochs:g}",
                     hf_repo, budget, rate, benchmark))
    for res in finetune.starmap(jobs):
        print("\n=====", res["tag"], "=====")
        print("exit", res["exit"], "| cost ~$", res["cost"])
        if "bench" in res:
            print(res["bench"])
        if res["evals"]:
            best = min(res["evals"], key=lambda x: x[1])
            print(f"eval_loss: first {res['evals'][0]}, best {best}, last {res['evals'][-1]}")
        if res.get("uploaded"):
            print(f"uploaded to {hf_repo}/{res['tag']}/")