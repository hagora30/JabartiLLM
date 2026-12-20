import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]   # repository root

GPU = os.environ.get("JABARTI_GPU", "A100-40GB")
# $/second, from modal.com/pricing (check it; rates change)
GPU_RATE = {"L40S": 0.000542, "A100-40GB": 0.000583, "A100-80GB": 0.000694, "H100": 0.001097}
EXTRA_RATE = 0.00008  # CPU + RAM + safety margin, $/s

# Set this to YOUR local version (run: pip show tokenizers). The newest release
# on PyPI removed Tokenizer.encode_batch, which jabarti_llm/tokenizer.py calls.
TOKENIZERS_PIN = "tokenizers==0.23.3"

app = modal.App("jabarti-pretrain")
data_vol = modal.Volume.from_name("jabarti-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("jabarti-pretrain-ckpt", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pandas", "pyarrow", TOKENIZERS_PIN,
                 "huggingface_hub", "trackio", "tqdm")
    .env({"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(str(HERE / "jabarti_llm"), "/workspace/jabarti_llm")
    .add_local_file(str(HERE / "train" / "run_pretrain.py"), "/workspace/run_pretrain.py")
)

LAUNCHER = """
import runpy, sys, torch
torch.set_float32_matmul_precision("high")
sys.argv = ["run_pretrain.py"] + sys.argv[1:]
runpy.run_path("run_pretrain.py", run_name="__main__")
"""


def _step_of(p: Path) -> int:
    m = re.search(r"_step(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


@app.function(
    image=image, gpu=GPU, cpu=2, memory=12288, timeout=24 * 3600,
    volumes={"/data": data_vol, "/ckpt": ckpt_vol},
    secrets=[modal.Secret.from_name("huggingface-secret-2")],  # must expose HF_TOKEN
)
def pretrain(epochs: float, micro_batch: int, accum: int, lr: float, warmup: int,
             save_every: int, tag: str, hf_repo: str, budget: float,
             rate: float, resume: bool, benchmark: bool, trackio_space: str):
    from huggingface_hub import HfApi

    # 1) data -> local disk (memmap over a network volume is slow)
    local = Path("/tmp/data"); local.mkdir(exist_ok=True)
    for name in ("train.bin", "eval.bin", "meta.json"):
        shutil.copy(f"/data/{name}", local / name)
    tokens = (local / "train.bin").stat().st_size // 2
    eff = micro_batch * accum
    est_steps = int(epochs * tokens / (eff * 1024))
    print(f"train tokens {tokens:,}; effective batch {eff}; ~{est_steps:,} steps")

    ckpt_dir = Path(f"/ckpt/{tag}"); ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path("/workspace/launch.py").write_text(LAUNCHER)

    cmd = ["python", "/workspace/launch.py", "--data-dir", str(local),
           "--epochs", str(epochs), "--batch-size", str(micro_batch),
           "--accumulation-steps", str(accum), "--lr", str(lr),
           "--warmup", str(warmup), "--weight-decay", "0.1",
           "--shuffle-seed", "42", "--print-every", "50",
           "--checkpoint-dir", str(ckpt_dir), "--device", "cuda"]
    if benchmark:
        cmd += ["--steps", "30", "--warmup", "10", "--eval-every", "25",
                "--sample-every", "25", "--save-every", "0"]
    else:
        cmd += ["--save-every", str(save_every), "--eval-every", "250",
                "--sample-every", "1000"]
        if resume:
            ckpts = sorted(ckpt_dir.glob("*_step*.pt"), key=_step_of)
            if ckpts:
                cmd += ["--resume", str(ckpts[-1])]
                print(f"resuming from {ckpts[-1].name}")
            else:
                from huggingface_hub import hf_hub_download
                prefix = f"checkpoints/{tag}/"
                names = [f for f in HfApi().list_repo_files(hf_repo, repo_type="model")
                         if f.startswith(prefix) and _step_of(Path(f)) >= 0]
                if names:
                    best = max(names, key=lambda f: _step_of(Path(f)))
                    got = hf_hub_download(hf_repo, best, repo_type="model",
                                          local_dir="/tmp/hfdl")
                    dest = ckpt_dir / Path(best).name
                    shutil.copy(got, dest)
                    cmd += ["--resume", str(dest)]
                    print(f"resuming from HF: {best}")
                else:
                    print("no checkpoint found; starting from scratch")

    api = HfApi()
    if not benchmark:
        api.create_repo(hf_repo, repo_type="model", private=True, exist_ok=True)

    t0 = time.time()
    stop = threading.Event()
    env = dict(os.environ)
    if trackio_space and not benchmark:
        env["TRACKIO_SPACE_ID"] = trackio_space  # live dashboard on a HF Space
        print(f"trackio dashboard: https://huggingface.co/spaces/{trackio_space}")
    proc = subprocess.Popen(cmd, cwd="/workspace", env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    uploaded, sizes = set(), {}

    def sync(final=False):
        for f in sorted(ckpt_dir.glob("*.pt"), key=_step_of):
            if f.name in uploaded:
                continue
            stable = sizes.get(f.name) == f.stat().st_size and (
                final or time.time() - f.stat().st_mtime > 20)
            sizes[f.name] = f.stat().st_size
            if not stable:
                continue
            try:
                api.upload_file(path_or_fileobj=str(f),
                                path_in_repo=f"checkpoints/{tag}/{f.name}",
                                repo_id=hf_repo, repo_type="model")
                uploaded.add(f.name)
                print(f"[hf] uploaded {f.name}")
            except Exception as e:  # keep training even if HF hiccups
                print(f"[hf] upload failed for {f.name}: {e}")
        # keep only the 2 newest uploaded step checkpoints on the volume
        done = [f for f in sorted(ckpt_dir.glob("*_step*.pt"), key=_step_of)
                if f.name in uploaded]
        for old in done[:-2]:
            old.unlink(missing_ok=True)
        ckpt_vol.commit()

    def watcher():
        while not stop.wait(45):
            spent = (time.time() - t0) * rate
            if spent > budget:
                print(f"[budget] ${spent:.2f} > ${budget:.2f}: stopping training")
                proc.terminate()
                return
            if not benchmark:
                sync()

    th = threading.Thread(target=watcher, daemon=True); th.start()

    log = open(ckpt_dir / "pretrain.log", "a", encoding="utf-8")
    bench = None
    for line in proc.stdout:
        if "%|" in line:          # skip tqdm bars, keep real log lines
            continue
        print(line, end=""); log.write(line)
        m = re.search(r"done: (\d+) steps in ([\d.]+)s", line)
        if m:
            bench = (int(m.group(1)), float(m.group(2)))
    proc.wait(); stop.set(); th.join(); log.close()

    if benchmark:
        if bench:
            n, sec = bench
            per = sec / n
            print("\n===== BENCHMARK =====")
            print(f"{GPU}: {per:.2f} s/step (includes one eval + one sample, so slightly pessimistic)")
            print(f"full run ~{est_steps:,} steps -> {est_steps*per/3600:.1f} h "
                  f"-> ~${est_steps*per*rate:.2f}")
        return

    sync(final=True)
    api.upload_file(path_or_fileobj=str(ckpt_dir / "pretrain.log"),
                    path_in_repo=f"checkpoints/{tag}/pretrain.log",
                    repo_id=hf_repo, repo_type="model")
    print(f"finished (exit {proc.returncode}); spent ~${(time.time()-t0)*rate:.2f}")


@app.local_entrypoint()
def main(epochs: float = 4.0, micro_batch: int = 16, accum: int = 14,
         lr: float = 6e-4, warmup: int = 500, save_every: int = 1000,
         budget: float = 19.0, tag: str = "jabarti-512x8-v2",
         hf_repo: str = "hagora-30/Building-LLM-Pretraining-Checkpoints",
         resume: bool = False, benchmark: bool = False,
         trackio_space: str = "hagora-30/jabarti-pretrain-trackio"):
    rate = GPU_RATE[GPU] + EXTRA_RATE
    pretrain.remote(epochs, micro_batch, accum, lr, warmup, save_every, tag,
                    hf_repo, budget, rate, resume, benchmark, trackio_space)