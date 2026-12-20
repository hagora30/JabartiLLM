"""Per-language loss, bits-per-byte, and a train/eval leakage check.

Reuses the loading and formatting code from compare_base_vs_finetuned.py, so the
overall numbers must match that script (the check line at the top confirms it).

    python evaluation/eval_breakdown.py        # defaults: the final models from the Hub
"""
import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from jabarti_llm import Tokenizer
from jabarti_llm.data.chat import chat_collate_fn

from compare_base_vs_finetuned import (BASE_FILE, BASE_REPO, DEFAULT_EVAL, FINETUNED_FILE, FINETUNED_REPO,
                                       ROOT, load_model, make_examples, resolve_checkpoint)

DEFAULT_TRAIN = ROOT / "scripts/build-tokenizer/output/ft_train_filtered.parquet"


def norm(text):
    return re.sub(r"[\W_]+", " ", str(text).casefold(), flags=re.UNICODE).strip()


@torch.inference_mode()
def per_example(model, examples, batch_size, device, pad_id):
    loader = DataLoader(examples, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda b: chat_collate_fn(b, pad_id=pad_id))
    losses, counts = [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        logits, _, _ = model(ids)
        mask = targets.ne(pad_id)
        token_loss = F.cross_entropy(logits.transpose(1, 2), targets,
                                     ignore_index=pad_id, reduction="none")
        n = mask.sum(dim=1).clamp(min=1)
        losses += ((token_loss * mask).sum(dim=1) / n).cpu().tolist()
        counts += n.cpu().tolist()
    return losses, counts


def summarize(idx, losses, counts, byte_counts):
    if not idx:
        return None
    nll = sum(losses[i] * counts[i] for i in idx)
    toks = sum(counts[i] for i in idx)
    nbytes = sum(byte_counts[i] for i in idx)
    loss = nll / toks
    return {"n": len(idx), "loss": loss, "ppl": math.exp(min(loss, 80)),
            "bpb": nll / math.log(2) / nbytes}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-checkpoint", type=Path)
    ap.add_argument("--finetuned-checkpoint", type=Path)
    ap.add_argument("--eval-data", type=Path, default=DEFAULT_EVAL)
    ap.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "finetuning" / "eval_breakdown.txt")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    tokenizer = Tokenizer.from_file()
    base = load_model(resolve_checkpoint(args.base_checkpoint, BASE_REPO, BASE_FILE), device)
    ft = load_model(resolve_checkpoint(args.finetuned_checkpoint, FINETUNED_REPO, FINETUNED_FILE), device)
    frame = pd.read_parquet(args.eval_data, columns=["question", "answer", "language"])
    examples, rows, skipped = make_examples(frame, tokenizer, base.config)
    byte_counts = [max(1, len(r["reference"].encode("utf-8"))) for r in rows]

    # ---- leakage check: exact (normalized) match against the training set
    train = pd.read_parquet(args.train_data, columns=["question", "answer"])
    train_q = set(train["question"].map(norm))
    train_a = set(train["answer"].map(norm))
    q_hit = [norm(r["question"]) in train_q for r in rows]
    a_hit = [norm(r["reference"]) in train_a for r in rows]
    leaked = [i for i in range(len(rows)) if q_hit[i] or a_hit[i]]
    clean = [i for i in range(len(rows)) if not (q_hit[i] or a_hit[i])]

    langs = sorted({r["language"] for r in rows})
    groups = {"ALL": list(range(len(rows)))}
    for lang in langs:
        groups[f"lang={lang}"] = [i for i, r in enumerate(rows) if r["language"] == lang]
    groups["CLEAN (no train overlap)"] = clean
    groups["LEAKED (question or answer also in train)"] = leaked

    out = [f"Eval rows used: {len(rows)} ({skipped} skipped for context length)", ""]
    out += [f"Exact question overlap with train: {sum(q_hit)} rows ({100*sum(q_hit)/len(rows):.2f}%)",
            f"Exact answer overlap with train:   {sum(a_hit)} rows ({100*sum(a_hit)/len(rows):.2f}%)",
            f"Rows in either:                    {len(leaked)} rows ({100*len(leaked)/len(rows):.2f}%)", ""]

    split = min(4800, len(rows))
    for name, part in (("first 4800 rows", rows[:split]), ("remaining rows", rows[split:])):
        if part:
            share = {l: sum(r["language"] == l for r in part) / len(part) for l in langs}
            out.append(f"Language mix, {name}: " + ", ".join(f"{l} {100*s:.0f}%" for l, s in share.items()))
    out.append("")

    results = {}
    for name, model in (("Base", base), ("Fine-tuned", ft)):
        losses, counts = per_example(model, examples, args.batch_size, device, base.config.pad_id)
        results[name] = {g: summarize(idx, losses, counts, byte_counts) for g, idx in groups.items()}
        print(f"{name}: overall loss {results[name]['ALL']['loss']:.4f} (should match compare script)")

    out += ["| Subset | Rows | Base loss | FT loss | Base ppl | FT ppl | Base bits/byte | FT bits/byte |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        b, f = results["Base"][g], results["Fine-tuned"][g]
        if b is None:
            continue
        out.append(f"| {g} | {b['n']} | {b['loss']:.4f} | {f['loss']:.4f} | {b['ppl']:.2f} | "
                   f"{f['ppl']:.2f} | {b['bpb']:.3f} | {f['bpb']:.3f} |")
    out += ["", "bits/byte = answer negative log-likelihood (including EOS) divided by the UTF-8",
            "bytes of the reference answer; it does not depend on the tokenizer."]
    text = "\n".join(out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()