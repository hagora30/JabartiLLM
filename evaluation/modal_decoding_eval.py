import collections
import re
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]   # repository root


def _results(name):
    """results/<name>/ (created on demand)."""
    folder = HERE / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
TOKENIZERS_PIN = "tokenizers==0.23.3"

app = modal.App("jabarti-decoding-eval")
vol = modal.Volume.from_name("jabarti-rag", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pandas", "pyarrow", TOKENIZERS_PIN, "huggingface_hub", "trackio", "tqdm")
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(str(HERE / "jabarti_llm"), "/workspace/jabarti_llm")
)
DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")


def words(t):
    t = DIAC.sub("", str(t))
    t = re.sub("[أإآٱ]", "ا", t).replace("ى", "ي")
    return re.findall(r"\w+", t.casefold())


def f1(pred, ref):
    p, r = words(pred), words(ref)
    if not p or not r:
        return 0.0
    common = sum((collections.Counter(p) & collections.Counter(r)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(r)
    return 2 * pr * rc / (pr + rc)


def has_loop(text):
    w = words(text)
    grams = collections.Counter(tuple(w[i:i + 3]) for i in range(len(w) - 2))
    return any(c >= 3 for c in grams.values())


@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=2, memory=12288, timeout=3600, volumes={"/rag": vol})
def run(name: str, no_repeat: int, penalty: float, n_questions: int = 200):
    import pandas as pd
    import torch
    from jabarti_llm import GPT, ModelConfig, Tokenizer
    from jabarti_llm.config import GenerationConfig
    from jabarti_llm.data.chat import format_chat, system_for
    from jabarti_llm.generation import generate_ids

    dev = torch.device("cuda")
    tok = Tokenizer.from_file()
    ck = torch.load("/rag/ckpt/rag/finetune_chat_lora_final.pt", map_location="cpu", weights_only=False)
    model = GPT(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    df = pd.read_parquet("/rag/ft/rag_eval.parquet")
    df = df[df["type"] != "unanswerable"].sample(n_questions, random_state=11)
    cfg = GenerationConfig.greedy()
    cfg.max_new_tokens = 96
    cfg.no_repeat_ngram_size = no_repeat
    cfg.repetition_penalty = penalty

    ended = loops = 0
    lengths, scores = [], []
    for r in df.itertuples():
        prompt_ids, _ = format_chat(tok, r.question, system=system_for(r.question))
        out = generate_ids(model, prompt_ids, cfg, eos_id=tok.EOS, device=dev)
        produced = out[len(prompt_ids):]
        ended += bool(produced) and produced[-1] == tok.EOS
        text = tok.decode(produced)
        loops += has_loop(text)
        lengths.append(len(words(text)))
        scores.append(f1(text, r.answer))
    n = len(df)
    return {"name": name, "eos": 100 * ended / n, "loop": 100 * loops / n,
            "len": sum(lengths) / n, "f1": 100 * sum(scores) / n}


@app.local_entrypoint()
def main():
    jobs = [("greedy (current)", 0, 1.0), ("no-repeat 3-gram", 3, 1.0), ("no-repeat 4-gram", 4, 1.0),
            ("no-repeat 6-gram", 6, 1.0), ("penalty 1.15", 0, 1.15), ("4-gram + penalty 1.1", 4, 1.1)]
    rows = list(run.starmap(jobs))
    lines = ["| setting | ended with EOS % | looping answers % | mean words | token-F1 vs reference % |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['eos']:.1f} | {r['loop']:.1f} | {r['len']:.1f} | {r['f1']:.1f} |")
    text = "\n".join(lines)
    print(text)
    (_results("decoding") / "decoding_eval.txt").write_text(text, encoding="utf-8")