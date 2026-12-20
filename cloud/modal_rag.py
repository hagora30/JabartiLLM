import collections
import math
import os
import re
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[1]   # repository root


def _results(name):
    """results/<name>/ (created on demand)."""
    folder = HERE / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder
REPO = "bakrianoo/jabarti-llm-dataset"
BASE_REPO = "hagora-30/Building-LLM-Pretraining-Checkpoints"
BASE_FILE = "checkpoints/jabarti-512x8-v2/pretrain_final.pt"
OUT_REPO = "hagora-30/jabarti-finetune-lora-v2"
TOKENIZERS_PIN = "tokenizers==0.23.3"
RATE = 0.000583 + 0.00008          # A100-40GB + CPU/RAM, $/s
REFUSAL = "لا تتوفر"

app = modal.App("jabarti-rag-exp")
vol = modal.Volume.from_name("jabarti-rag", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pandas", "pyarrow", "fastparquet", "sentence-transformers",
                 "datasets", TOKENIZERS_PIN, "huggingface_hub", "trackio", "tqdm")
    .env({"PYTHONPATH": "/workspace", "PYTHONUNBUFFERED": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(str(HERE / "jabarti_llm"), "/workspace/jabarti_llm")
    .add_local_file(str(HERE / "train" / "run_finetune_lora.py"), "/workspace/run_finetune_lora.py")
)
secrets = [modal.Secret.from_name("huggingface-secret")]

DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")


def norm_ar(t):
    t = DIAC.sub("", str(t))
    return re.sub("[أإآٱ]", "ا", t).replace("ى", "ي")


# --------------------------------------------------------------------------- prep
@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=4, memory=24576, timeout=3600,
              volumes={"/rag": vol}, secrets=secrets)
def prep(max_chunk_tokens: int = 180, k: int = 3, n_heldout: int = 1500, seed: int = 42,
         max_total: int = 1000):
    import random
    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file("/workspace/jabarti_llm/assets/tokenizer.json")
    chunks = pd.read_parquet("/rag/chunks.parquet")
    emb = torch.tensor(np.load("/rag/multilingual-e5-small_corpus.npy")).cuda()
    by_article = collections.defaultdict(set)
    for i, a in enumerate(chunks["article_id"].astype(str)):
        by_article[a].add(i)

    df = load_dataset(REPO, "finetune", split="train").to_pandas().reset_index(drop=True)
    model = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda").half()
    q = model.encode(["query: " + norm_ar(x) for x in df["question"]], batch_size=256,
                     normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
    top = []
    for s in range(0, len(q), 512):
        top += (q[s:s + 512] @ emb.T).topk(k, dim=1).indices.cpu().tolist()

    cache = {}

    def clip(ci):
        if ci not in cache:
            ids = tk.encode(str(chunks["text"].iloc[ci]), add_special_tokens=False).ids
            cache[ci] = tk.decode(ids[:max_chunk_tokens]) if len(ids) > max_chunk_tokens else tk.decode(ids)
        return cache[ci]

    rag_q, hit = [], []
    for r, row in zip(df.itertuples(index=False), top):
        body = "\n".join(f"[{j + 1}] {clip(ci)}" for j, ci in enumerate(row))
        if r.language == "ar":
            rag_q.append(f"السياق:\n{body}\n\nالسؤال: {r.question}")
        else:
            rag_q.append(f"Context:\n{body}\n\nQuestion: {r.question}")
        gold = by_article.get(str(r.source_article_id), set())
        hit.append(bool(gold & set(row)))
    df["rag_question"] = rag_q
    df["gold_hit"] = hit

    est = [len(tk.encode(a, add_special_tokens=False).ids) + len(tk.encode(b, add_special_tokens=False).ids) + 60
           for a, b in zip(df["rag_question"], df["answer"])]
    df["est_len"] = est
    keep = df["est_len"] <= max_total
    dropped = int((~keep).sum())
    df = df[keep].reset_index(drop=True)

    ids = sorted(df["source_article_id"].unique())
    held = set(random.Random(seed).sample(ids, n_heldout))
    is_test = df["source_article_id"].isin(held)
    os.makedirs("/rag/ft", exist_ok=True)
    cols = ["question", "answer", "language", "type", "difficulty", "source_article_id", "gold_hit"]
    for part, frame in (("train", df[~is_test]), ("eval", df[is_test])):
        frame[cols].to_parquet(f"/rag/ft/closedbook_{part}.parquet")
        rag = frame[cols].copy()
        rag["question"] = frame["rag_question"]
        rag.to_parquet(f"/rag/ft/rag_{part}.parquet")
    vol.commit()
    te = df[is_test]
    return "\n".join([
        f"rows kept {len(df)} (dropped {dropped} longer than {max_total} est. tokens)",
        f"train rows {int((~is_test).sum())}, held-out rows {int(is_test.sum())} from {len(held)} articles",
        f"retrieval hit@{k} (gold article in top-{k}): train {df[~is_test]['gold_hit'].mean()*100:.1f}%, "
        f"held-out {te['gold_hit'].mean()*100:.1f}%",
        f"est. total tokens per RAG example: mean {df['est_len'].mean():.0f}, max {df['est_len'].max()}",
        f"held-out by type: {dict(collections.Counter(te['type']))}"])


# --------------------------------------------------------------------------- train
@app.function(image=image, gpu="A100-40GB", cpu=2, memory=12288, timeout=6 * 3600,
              volumes={"/rag": vol}, secrets=secrets)
def train(mode: str, epochs: float, lr: float, rank: int, budget: float, benchmark: bool):
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    base = hf_hub_download(BASE_REPO, BASE_FILE, repo_type="model", local_dir="/tmp/base")
    step = torch.load(base, map_location="cpu", weights_only=False)["step"]
    print(f"[{mode}] base checkpoint step {step}")
    if step < 12000:
        raise RuntimeError("stale base checkpoint")
    out = Path(f"/rag/ckpt/{mode}" + ("-bench" if benchmark else ""))
    out.mkdir(parents=True, exist_ok=True)
    Path("/workspace/launch.py").write_text(
        'import runpy, sys, torch\ntorch.set_float32_matmul_precision("high")\n'
        'sys.argv = ["run_finetune_lora.py"] + sys.argv[1:]\n'
        'runpy.run_path("run_finetune_lora.py", run_name="__main__")\n')
    micro, accum = (28, 8) if mode == "closedbook" else (16, 14)       # both = effective batch 224
    cmd = ["python", "/workspace/launch.py", "--resume", base, "--epochs", str(epochs),
           "--batch-size", str(micro), "--accumulation-steps", str(accum), "--lr", str(lr),
           "--warmup", "100", "--lora-r", str(rank), "--lora-alpha", str(2 * rank),
           "--shuffle-seed", "42", "--print-every", "50", "--eval-every", "200",
           "--eval-batches", "1000", "--sample-every", "0", "--save-every", "0",
           "--checkpoint-dir", str(out)]
    if benchmark:
        cmd += ["--steps", "20", "--warmup", "5", "--eval-every", "10", "--eval-batches", "5"]
    env = dict(os.environ, FT_TRAIN=f"/rag/ft/{mode}_train.parquet", FT_EVAL=f"/rag/ft/{mode}_eval.parquet")

    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd="/workspace", env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in proc.stdout:
        if "%|" in line:
            continue
        print(f"[{mode}] {line}", end="")
        lines.append(line)
        if (time.time() - t0) * RATE > budget:
            print(f"[{mode}] BUDGET GUARD; stopping")
            proc.terminate()
            break
    proc.wait()
    text = "".join(lines)
    (out / "finetune.log").write_text(text, encoding="utf-8")
    evals = [(int(a), float(b)) for a, b in re.findall(r"step\s+(\d+)\s+eval_loss\s+([\d.]+)", text)]
    res = {"mode": mode, "exit": proc.returncode, "evals": evals, "cost": round((time.time() - t0) * RATE, 2)}
    if benchmark:
        d = re.search(r"done: (\d+) steps in ([\d.]+)s", text)
        pairs = re.search(r"([\d,]+) question/answer pairs", text)
        if d and pairs:
            per = float(d[2]) / int(d[1])
            steps = math.ceil(int(pairs[1].replace(",", "")) / (micro * accum)) * epochs
            res["bench"] = f"{per:.2f} s/step, ~{int(steps)} steps -> ~${steps * per * RATE:.2f}"
        return res
    vol.commit()
    final = out / "finetune_chat_lora_final.pt"
    if final.exists():
        api = HfApi()
        api.create_repo(OUT_REPO, repo_type="model", private=True, exist_ok=True)
        for f in (final, out / "finetune.log"):
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"rag-exp/{mode}/{f.name}",
                            repo_id=OUT_REPO, repo_type="model")
        res["uploaded"] = True
    return res


# --------------------------------------------------------------------------- eval
@app.function(image=image, gpu="A100-40GB", cpu=2, memory=16384, timeout=3600, volumes={"/rag": vol})
def evaluate():
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from jabarti_llm import GPT, ModelConfig, Tokenizer, format_chat
    from jabarti_llm.config import GenerationConfig
    from jabarti_llm.data.chat import DEFAULT_SYSTEM, chat_collate_fn
    from jabarti_llm.generation import generate

    dev = torch.device("cuda")
    tok = Tokenizer.from_file()
    cfg_gen = GenerationConfig.greedy()
    cfg_gen.max_new_tokens = 40
    per_mode = {}
    for mode in ("closedbook", "rag"):
        ck = torch.load(f"/rag/ckpt/{mode}/finetune_chat_lora_final.pt", map_location="cpu", weights_only=False)
        model = GPT(ModelConfig(**ck["model_config"]))
        model.load_state_dict(ck["model"])
        model.to(dev).eval()
        df = pd.read_parquet(f"/rag/ft/{mode}_eval.parquet")
        idx, examples = [], []
        for i, r in enumerate(df.itertuples(index=False)):
            ins, labels = format_chat(tok, r.question, r.answer, system=DEFAULT_SYSTEM.get(r.language, DEFAULT_SYSTEM["en"]))
            if len(ins) > model.config.max_seq_len:
                continue
            idx.append(i)
            examples.append({"input_ids": torch.tensor(ins), "labels": torch.tensor(labels)})
        loader = DataLoader(examples, batch_size=8, shuffle=False,
                            collate_fn=lambda b: chat_collate_fn(b, pad_id=model.config.pad_id))
        nll = {}
        pos = 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in loader:
                ids, tg = batch["input_ids"].to(dev), batch["targets"].to(dev)
                logits, _, _ = model(ids)
                mask = tg.ne(model.config.pad_id)
                tl = F.cross_entropy(logits.float().transpose(1, 2), tg, ignore_index=model.config.pad_id, reduction="none")
                for k in range(ids.size(0)):
                    nll[idx[pos]] = float((tl[k] * mask[k]).sum())
                    pos += 1
        refusals = {}
        for name, sel in (("unans_ar", (df["type"] == "unanswerable") & (df["language"] == "ar")),
                          ("factual_ar", (df["type"] == "factual") & (df["language"] == "ar"))):
            rows = df[sel].head(100)
            n = sum(REFUSAL in generate(model, tok, r.question, cfg_gen, device=dev, chat=True) for r in rows.itertuples())
            refusals[name] = (n, len(rows))
        per_mode[mode] = (nll, refusals)
        del model
        torch.cuda.empty_cache()

    ev = pd.read_parquet("/rag/ft/rag_eval.parquet")
    common = sorted(set(per_mode["closedbook"][0]) & set(per_mode["rag"][0]))
    ev = ev.iloc[common].copy()
    ev["bytes"] = ev["answer"].map(lambda a: max(1, len(a.encode("utf-8"))))
    for mode in ("closedbook", "rag"):
        ev[mode] = [per_mode[mode][0][i] / math.log(2) for i in common]

    def table(col):
        lines = [f"| {col} | rows | closed-book bits/byte | RAG bits/byte |", "| --- | ---: | ---: | ---: |"]
        for name, g in [("ALL", ev)] + list(ev.groupby(col)) if col != "ALL" else [("ALL", ev)]:
            if col != "ALL" and name == "ALL":
                g = ev
            lines.append(f"| {name} | {len(g)} | {g['closedbook'].sum() / g['bytes'].sum():.3f} | {g['rag'].sum() / g['bytes'].sum():.3f} |")
        return "\n".join(lines)

    out = [f"held-out rows compared: {len(ev)}", "", table("type"), "", table("language"), "", table("gold_hit"), ""]
    for mode in ("closedbook", "rag"):
        r = per_mode[mode][1]
        out.append(f"{mode}: Arabic refusal on unanswerable {r['unans_ar'][0]}/{r['unans_ar'][1]}; "
                   f"false refusal on answerable factual {r['factual_ar'][0]}/{r['factual_ar'][1]}")
    return "\n".join(out)


@app.local_entrypoint()
def main(stage: str = "prep", mode: str = "both", epochs: float = 8.0, lr: float = 2e-4,
         rank: int = 256, budget: float = 5.0, benchmark: bool = False):
    if stage == "prep":
        print(prep.remote())
    elif stage == "train":
        modes = ["closedbook", "rag"] if mode == "both" else [mode]
        for res in train.starmap([(m, epochs, lr, rank, budget, benchmark) for m in modes]):
            print(f"\n===== {res['mode']} =====\nexit {res['exit']} | cost ~${res['cost']}")
            if "bench" in res:
                print(res["bench"])
            if res["evals"]:
                best = min(res["evals"], key=lambda x: x[1])
                print(f"eval_loss: first {res['evals'][0]}, best {best}, last {res['evals'][-1]}")
    elif stage == "eval":
        text = evaluate.remote()
        print(text)
        (_results("rag") / "rag_experiment.txt").write_text(text, encoding="utf-8")