import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]   # repository root
OUT = ROOT / "results" / "tokenizer"
OUT.mkdir(parents=True, exist_ok=True)
TRAIN = ROOT / "scripts/build-tokenizer/output/ft_train_filtered.parquet"
JABARTI = ROOT / "jabarti_llm/assets/tokenizer.json"
HF_TOKENIZERS = [
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
    "bigscience/bloom-560m",
    "FacebookAI/xlm-roberta-base",
    "aubmindlab/aragpt2-base",
]
N = 3000

frame = pd.read_parquet(TRAIN, columns=["question", "answer", "language"])
texts = {}
for lang in ("ar", "en"):
    part = frame[frame["language"] == lang].sample(N, random_state=0)
    texts[lang] = (part["question"].astype(str) + " " + part["answer"].astype(str)).tolist()

tokenizers = {"Jabarti (yours)": Tokenizer.from_file(str(JABARTI))}
for repo in HF_TOKENIZERS:
    try:
        tokenizers[repo.split("/")[-1]] = Tokenizer.from_file(
            hf_hub_download(repo, "tokenizer.json"))
    except Exception as e:  # keep going if one repo has no tokenizer.json
        print(f"skipped {repo}: {type(e).__name__}")

rows = []
for name, tok in tokenizers.items():
    row = {"tokenizer": name, "vocab": tok.get_vocab_size()}
    for lang, items in texts.items():
        words = sum(len(t.split()) for t in items)
        nbytes = sum(len(t.encode("utf-8")) for t in items)
        ntok = sum(len(e.ids) for e in tok.encode_batch(items, add_special_tokens=False))
        row[f"{lang} tokens/word"] = ntok / words
        row[f"{lang} bytes/token"] = nbytes / ntok
    rows.append(row)

table = pd.DataFrame(rows).round(2)
text = table.to_string(index=False)
try:
    text = table.to_markdown(index=False)
except Exception:
    text = table.to_string(index=False)
print(text)
(OUT / "tokenizer_fertility.txt").write_text(text, encoding="utf-8")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, lang, title in ((axes[0], "ar", "Arabic"), (axes[1], "en", "English")):
        ordered = table.sort_values(f"{lang} tokens/word")
        colors = ["#2ca02c" if n.startswith("Jabarti") else "#999999" for n in ordered["tokenizer"]]
        ax.barh(ordered["tokenizer"], ordered[f"{lang} tokens/word"], color=colors)
        ax.set_title(f"{title}: tokens per word (lower is better)")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "tokenizer_fertility.png", dpi=200)
    print("saved tokenizer_fertility.png")
except ImportError:
    print("matplotlib missing; skipped the chart")