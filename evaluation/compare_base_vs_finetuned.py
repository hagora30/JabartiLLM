"""Compare the base and fine-tuned Jabarti checkpoints on chat evaluation data.

The quality scores are transparent automatic proxies: ROUGE-L F1 against the
reference answer, and a basic non-empty/length check for instruction following.
They are useful for side-by-side tracking, but are not human quality ratings.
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

from huggingface_hub import hf_hub_download

from jabarti_llm import GPT, ModelConfig, Tokenizer, format_chat
from jabarti_llm.data.chat import DEFAULT_SYSTEM
from jabarti_llm.data.chat import chat_collate_fn
from jabarti_llm.generation import generate
from jabarti_llm.config import GenerationConfig


ROOT = Path(__file__).resolve().parents[1]   # repository root
DEFAULT_EVAL = ROOT / "scripts/build-tokenizer/output/ft_eval_filtered.parquet"
DEFAULT_FINETUNED = ROOT / "artifacts" / "finetune_chat_lora_final.pt"   # absent -> downloaded from the Hub
BASE_REPO = "hagora-30/Building-LLM-Pretraining-Checkpoints"
BASE_FILE = "checkpoints/jabarti-512x8-v2/pretrain_final.pt"
FINETUNED_REPO = "hagora-30/jabarti-finetune-lora-v2"
FINETUNED_FILE = "r256-ep15/finetune_chat_lora_final.pt"


def resolve_checkpoint(path, repo_id, filename):
    if path is not None:
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model"))


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config_data = checkpoint.get("model_config")
    weights = checkpoint.get("model", checkpoint.get("state_dict"))
    if config_data is None or weights is None:
        raise ValueError(f"{path} is not a Jabarti checkpoint with model_config and model weights")
    model = GPT(ModelConfig(**config_data))
    model.load_state_dict(weights)
    model.to(device).eval()
    return model


def make_examples(frame, tokenizer, config):
    examples, rows = [], []
    skipped = 0
    for row in frame.itertuples(index=False):
        question, answer, language = str(row.question), str(row.answer), str(row.language)
        system = DEFAULT_SYSTEM.get(language, DEFAULT_SYSTEM["en"])
        inputs, labels = format_chat(tokenizer, question, answer, system=system)
        if len(inputs) > config.max_seq_len:
            skipped += 1
            continue
        examples.append({"input_ids": torch.tensor(inputs), "labels": torch.tensor(labels)})
        rows.append({"question": question, "reference": answer, "language": language})
    return examples, rows, skipped


@torch.inference_mode()
def evaluate_loss(model, examples, batch_size, device, pad_id):
    loader = DataLoader(examples, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda batch: chat_collate_fn(batch, pad_id=pad_id))
    per_example_losses = []
    per_example_tokens = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        logits, _, _ = model(input_ids)
        mask = targets.ne(pad_id)
        token_losses = F.cross_entropy(
            logits.transpose(1, 2), targets, ignore_index=pad_id, reduction="none"
        )
        token_counts = mask.sum(dim=1).clamp(min=1)
        batch_losses = (token_losses * mask).sum(dim=1) / token_counts
        per_example_losses.extend(batch_losses.cpu().tolist())
        per_example_tokens.extend(token_counts.cpu().tolist())
    loss = sum(value * count for value, count in zip(per_example_losses, per_example_tokens)) / sum(per_example_tokens)
    return loss, math.exp(min(loss, 80.0)), per_example_losses


def rouge_l_f1(prediction, reference):
    """Whitespace-token ROUGE-L F1, dependency-free and language-neutral."""
    pred = re.findall(r"\w+", prediction.casefold(), flags=re.UNICODE)
    ref = re.findall(r"\w+", reference.casefold(), flags=re.UNICODE)
    if not pred or not ref:
        return 0.0
    previous = [0] * (len(ref) + 1)
    for token in pred:
        current = [0]
        for j, ref_token in enumerate(ref, 1):
            current.append(previous[j - 1] + 1 if token == ref_token
                           else max(previous[j], current[-1]))
        previous = current
    common = previous[-1]
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def generate_answers(model, rows, tokenizer, device, max_new_tokens):
    config = GenerationConfig.greedy()
    config.max_new_tokens = max_new_tokens
    answers = []
    for row in rows:
        answers.append(generate(model, tokenizer, row["question"], config,
                               device=device, chat=True).strip())
    return answers


def quality_scores(rows, predictions):
    by_language = {"ar": [], "en": []}
    instruction = []
    for row, prediction in zip(rows, predictions):
        lang = "ar" if row["language"] == "ar" else "en"
        by_language[lang].append(rouge_l_f1(prediction, row["reference"]))
        # Operational proxy only: a usable answer is non-empty and not a one-token stub.
        instruction.append(len(re.findall(r"\w+", prediction, flags=re.UNICODE)) >= 2)
    mean = lambda values: 100 * sum(values) / len(values) if values else float("nan")
    return {"ar": mean(by_language["ar"]), "en": mean(by_language["en"]),
            "instruction": mean(instruction)}


def make_diagram(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Base": "#377eb8", "Fine-tuned": "#2ca02c"}
    fig, axis = plt.subplots(figsize=(15, 7))
    window = min(100, len(results["Base"]["per_example_loss"]))
    for name in ("Base", "Fine-tuned"):
        values = results[name]["per_example_loss"]
        x = range(1, len(values) + 1)
        axis.plot(x, values, color=colors[name], alpha=.22, linewidth=.7,
                  label=f"{name} Per-example Loss")
        if len(values) >= window:
            rolling = pd.Series(values).rolling(window=window, min_periods=window).mean()
            axis.plot(x, rolling, color=colors[name], linewidth=2.2,
                      label=f"{name} {window}-example Moving Average")
    axis.set_xlabel("Evaluation Examples")
    axis.set_ylabel("Answer-token Loss")
    axis.set_title("Jabarti LLM - Base vs Fine-tuned Evaluation Loss Curves")
    axis.grid(True, alpha=.3)
    axis.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, help="base .pt path (default: download from Hugging Face)")
    parser.add_argument("--finetuned-checkpoint", type=Path, default=DEFAULT_FINETUNED,
                        help="fine-tuned .pt path (default: download r256-ep15 from Hugging Face)")
    parser.add_argument("--eval-data", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "finetuning" / "model_comparison.txt")
    parser.add_argument("--diagram", type=Path, default=ROOT / "results" / "finetuning" / "model_comparison.png")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--generation-limit", type=int, default=100,
                        help="number of reproducibly sampled evaluation questions to generate answers for")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.eval_data.is_file():
        raise FileNotFoundError(f"Evaluation parquet not found: {args.eval_data}")
    if args.batch_size < 1 or args.generation_limit < 1:
        parser.error("--batch-size and --generation-limit must be positive")

    base_path = resolve_checkpoint(args.base_checkpoint, BASE_REPO, BASE_FILE)
    if args.finetuned_checkpoint.is_file():
        ft_path = args.finetuned_checkpoint
    else:
        ft_path = resolve_checkpoint(None, FINETUNED_REPO, FINETUNED_FILE)

    device = torch.device(args.device)
    tokenizer = Tokenizer.from_file()
    frame = pd.read_parquet(args.eval_data, columns=["question", "answer", "language"])
    base_model = load_model(base_path, device)
    ft_model = load_model(ft_path, device)
    if base_model.config != ft_model.config:
        raise ValueError("Base and fine-tuned model configurations differ; comparison would be invalid.")
    examples, rows, skipped = make_examples(frame, tokenizer, base_model.config)
    if not examples:
        raise ValueError("No evaluation rows fit the model context length.")

    results = {}
    for name, model in (("Base", base_model), ("Fine-tuned", ft_model)):
        loss, perplexity, per_example_loss = evaluate_loss(
            model, examples, args.batch_size, device, base_model.config.pad_id
        )
        results[name] = {"loss": loss, "perplexity": perplexity,
                         "ar": float("nan"), "en": float("nan"), "instruction": float("nan"),
                         "per_example_loss": per_example_loss}
        print(f"{name}: evaluation loss={loss:.4f}, perplexity={perplexity:.2f}")

    # Stable sample evenly spread through the filtered evaluation set.
    count = min(args.generation_limit, len(rows))
    indices = sorted({round(i * (len(rows) - 1) / max(1, count - 1)) for i in range(count)})
    sample = [rows[i] for i in indices]
    outputs = {}
    for name, model in (("Base", base_model), ("Fine-tuned", ft_model)):
        print(f"Generating {len(sample)} {name.lower()} answers...")
        outputs[name] = generate_answers(model, sample, tokenizer, device, args.max_new_tokens)
        results[name].update(quality_scores(sample, outputs[name]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.diagram.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Base vs Fine-tuned Model Evaluation", "",
             f"Evaluation data: {args.eval_data}",
             f"Checkpoints: base={base_path}; fine-tuned={ft_path}",
             f"Evaluation loss/perplexity: {len(examples)} rows ({skipped} over context limit skipped)",
             f"Generated answer comparison: {len(sample)} evenly spaced rows",
             "Quality scores are proxies: language quality is whitespace-token ROUGE-L F1 vs reference;",
             "instruction following is the percentage with at least two output tokens.",
             "These automatic proxies are not human quality judgments.", "",
             "| Metric | Base | Fine-tuned |", "| --- | ---: | ---: |"]
    metric_rows = [("Evaluation Loss", "loss", ".4f"), ("Perplexity", "perplexity", ".2f"),
                   ("Arabic Quality (ROUGE-L F1, %)", "ar", ".1f"),
                   ("English Quality (ROUGE-L F1, %)", "en", ".1f"),
                   ("Instruction Following (valid response, %)", "instruction", ".1f")]
    for label, key, spec in metric_rows:
        lines.append(f"| {label} | {format(results['Base'][key], spec)} | {format(results['Fine-tuned'][key], spec)} |")
    lines += ["", f"Answer comparison diagram: {args.diagram}", "", "Generated answer comparisons", ""]
    for i, row in enumerate(sample):
        lines += [f"### {i + 1}. [{row['language']}] {row['question']}",
                  f"Reference: {row['reference']}", f"Base: {outputs['Base'][i]}",
                  f"Fine-tuned: {outputs['Fine-tuned'][i]}", ""]
    args.output.write_text("\n".join(lines), encoding="utf-8")
    make_diagram(results, args.diagram)
    print(f"Report written to {args.output}")
    print(f"Comparison diagram written to {args.diagram}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
