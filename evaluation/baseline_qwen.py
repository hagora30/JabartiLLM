import math
import re
import sys
from pathlib import Path

import modal
import pandas as pd

HERE = Path(__file__).resolve().parents[1]   # repository root


def _results(name):
    """results/<name>/ (created on demand)."""
    folder = HERE / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
OUT = "scripts/build-tokenizer/output"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Jabarti r256-ep15 numbers from eval_breakdown.txt (same rows, same definition)
JABARTI = {"ALL": 0.519, "lang=ar": 0.461, "lang=en": 0.833, "CLEAN": 0.526}

app = modal.App("jabarti-baseline")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "accelerate", "pandas", "pyarrow")
    .add_local_file(str(HERE / OUT / "ft_eval_filtered.parquet"), "/data/ft_eval_filtered.parquet")
    .add_local_file(str(HERE / OUT / "ft_train_filtered.parquet"), "/data/ft_train_filtered.parquet")
)


def norm(text):
    return re.sub(r"[\W_]+", " ", str(text).casefold(), flags=re.UNICODE).strip()


def score(eval_path, train_path, model_name=MODEL, batch_size=16, max_len=1024):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device).eval()
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id

    ev = pd.read_parquet(eval_path, columns=["question", "answer", "language"])
    tr = pd.read_parquet(train_path, columns=["question", "answer"])
    train_q, train_a = set(tr["question"].map(norm)), set(tr["answer"].map(norm))

    items = []
    for i, r in enumerate(ev.itertuples(index=False)):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": str(r.question)}], tokenize=False, add_generation_prompt=True)
        p = tok(prompt, add_special_tokens=False).input_ids
        a = tok(str(r.answer), add_special_tokens=False).input_ids + [end_id]
        if len(p) + len(a) > max_len:
            continue
        items.append({"ids": p + a, "n_prompt": len(p), "lang": str(r.language),
                      "bytes": max(1, len(str(r.answer).encode("utf-8"))),
                      "clean": not (norm(r.question) in train_q or norm(r.answer) in train_a)})
    skipped = len(ev) - len(items)

    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    for s in range(0, len(order), batch_size):
        batch = [items[i] for i in order[s:s + batch_size]]
        width = max(len(b["ids"]) for b in batch)
        ids = torch.full((len(batch), width), pad_id)
        attn = torch.zeros((len(batch), width), dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.bool)
        for k, b in enumerate(batch):
            n = len(b["ids"])
            ids[k, :n] = torch.tensor(b["ids"])
            attn[k, :n] = 1
            mask[k, b["n_prompt"]:n] = True          # score answer + end token only
        ids, attn, mask = ids.to(device), attn.to(device), mask.to(device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1].float()
        nll = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        nll = (nll * mask[:, 1:]).sum(dim=1).cpu().tolist()
        for k, b in enumerate(batch):
            b["nll"] = nll[k]

    def bpb(sel):
        sel = [b for b in items if sel(b)]
        return len(sel), sum(b["nll"] for b in sel) / math.log(2) / sum(b["bytes"] for b in sel)

    groups = {"ALL": lambda b: True, "lang=ar": lambda b: b["lang"] == "ar",
              "lang=en": lambda b: b["lang"] == "en", "CLEAN": lambda b: b["clean"]}
    lines = [f"Model: {model_name} ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)",
             f"Rows scored: {len(items)} ({skipped} skipped for length)", "",
             "| Subset | Rows | Qwen2.5-0.5B-Instruct bits/byte | Jabarti r256 bits/byte |",
             "| --- | ---: | ---: | ---: |"]
    for name, fn in groups.items():
        n, v = bpb(fn)
        lines.append(f"| {name} | {n} | {v:.3f} | {JABARTI[name]:.3f} |")
    lines += ["", "Lower is better. Qwen was trained on far more data and is ~12x larger,",
              "so expect it to win; the point is the size of the gap."]
    return "\n".join(lines)


@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=2, memory=16384, timeout=3600)
def run_remote(batch_size: int = 16):
    return score("/data/ft_eval_filtered.parquet", "/data/ft_train_filtered.parquet",
                 batch_size=batch_size)


@app.local_entrypoint()
def main(batch_size: int = 16):
    text = run_remote.remote(batch_size)
    print(text)
    (_results("baselines") / "baseline_qwen.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(score(HERE / OUT / "ft_eval_filtered.parquet", HERE / OUT / "ft_train_filtered.parquet"))