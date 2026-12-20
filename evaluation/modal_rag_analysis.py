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

app = modal.App("jabarti-rag-analysis")
vol = modal.Volume.from_name("jabarti-rag", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "pandas", "pyarrow", "scipy", "sentence-transformers",
                 TOKENIZERS_PIN, "huggingface_hub", "trackio", "tqdm")
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(str(HERE / "jabarti_llm"), "/workspace/jabarti_llm")
)
DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u0640]")


def norm_ar(t):
    t = DIAC.sub("", str(t))
    return re.sub("[أإآٱ]", "ا", t).replace("ى", "ي")


@app.function(image=image, gpu=["L4", "A10G", "L40S"], cpu=4, memory=16384, timeout=3600,
              volumes={"/rag": vol})
def analyze():
    import numpy as np
    import pandas as pd
    import torch
    from scipy.stats import rankdata
    from sentence_transformers import SentenceTransformer
    from jabarti_llm import GPT, ModelConfig, Tokenizer
    from jabarti_llm.config import GenerationConfig
    from jabarti_llm.generation import generate

    # ---------- A: retrieval score vs unanswerable
    parts = [pd.read_parquet(f"/rag/ft/closedbook_{p}.parquet") for p in ("train", "eval")]
    df = pd.concat(parts, ignore_index=True)
    emb = torch.tensor(np.load("/rag/multilingual-e5-small_corpus.npy")).cuda()
    enc = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda").half()
    q = enc.encode(["query: " + norm_ar(x) for x in df["question"]], batch_size=256,
                   normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
    top1, top2 = [], []
    for s in range(0, len(q), 512):
        v = (q[s:s + 512] @ emb.T).topk(2, dim=1).values.float().cpu().numpy()
        top1 += v[:, 0].tolist()
        top2 += v[:, 1].tolist()
    df["top1"] = top1
    df["gap"] = np.array(top1) - np.array(top2)
    df["unans"] = (df["type"] == "unanswerable").astype(int)

    def auroc_low(scores, y):          # P(unanswerable has the LOWER score)
        r = rankdata(scores)
        n1, n0 = y.sum(), len(y) - y.sum()
        return 1 - (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

    out = [f"rows {len(df)}; unanswerable {int(df['unans'].sum())}", "",
           "| group | unanswerable | AUROC top-1 score | AUROC top1-top2 gap |", "| --- | ---: | ---: | ---: |"]
    for name, g in [("ALL", df)] + list(df.groupby("language")):
        y = g["unans"].to_numpy()
        out.append(f"| {name} | {int(y.sum())} | {auroc_low(g['top1'].to_numpy(), y):.3f} | "
                   f"{auroc_low(g['gap'].to_numpy(), y):.3f} |")
    out += ["", "Abstain when top-1 similarity < threshold (threshold set so a given share of ANSWERABLE",
            "questions would be wrongly refused):", "",
            "| language | wrong refusals | unanswerable caught |", "| --- | ---: | ---: |"]
    for lang, g in df.groupby("language"):
        s_ans = g.loc[g["unans"] == 0, "top1"].to_numpy()
        s_un = g.loc[g["unans"] == 1, "top1"].to_numpy()
        for rate in (0.05, 0.10, 0.20):
            tau = np.quantile(s_ans, rate)
            out.append(f"| {lang} | {rate*100:.0f}% | {(s_un < tau).mean()*100:.1f}% |")
    out += ["", "AUROC 0.5 = no signal, 1.0 = perfect."]

    # ---------- B: side-by-side examples
    tok = Tokenizer.from_file()
    gen = GenerationConfig.greedy()
    gen.max_new_tokens = 96
    dev = torch.device("cuda")
    models = {}
    for mode in ("closedbook", "rag"):
        ck = torch.load(f"/rag/ckpt/{mode}/finetune_chat_lora_final.pt", map_location="cpu", weights_only=False)
        m = GPT(ModelConfig(**ck["model_config"]))
        m.load_state_dict(ck["model"])
        models[mode] = m.to(dev).eval()
    cb = pd.read_parquet("/rag/ft/closedbook_eval.parquet")
    rg = pd.read_parquet("/rag/ft/rag_eval.parquet")
    pick = []
    for (typ, lang), n in (("factual", "ar"), 3), (("temporal", "ar"), 3), (("factual", "en"), 2), \
                           (("analytical", "ar"), 2), (("unanswerable", "ar"), 2):
        pool = cb[(cb["type"] == typ) & (cb["language"] == lang)]
        pick += pool.sample(min(n, len(pool)), random_state=7).index.tolist()
    md = ["# Closed-book vs RAG: random held-out examples", "",
          "Questions come from articles neither model trained on. Examples are random within each group, not cherry-picked.", ""]
    for i in pick:
        r = cb.loc[i]
        ctx = re.search(r"\[1\] (.{0,220})", rg.loc[i, "question"], flags=re.S)
        a_cb = generate(models["closedbook"], tok, r["question"], gen, device=dev, chat=True).strip()
        a_rg = generate(models["rag"], tok, rg.loc[i, "question"], gen, device=dev, chat=True).strip()
        md += [f"### [{r['language']} | {r['type']} | retrieval hit: {bool(r['gold_hit'])}] {r['question']}", "",
               f"- **Reference:** {r['answer']}", f"- **Closed-book:** {a_cb}", f"- **RAG:** {a_rg}",
               f"- *Top retrieved chunk begins:* {(ctx.group(1) if ctx else '').replace(chr(10), ' ')}", ""]
    return "\n".join(out), "\n".join(md)


@app.local_entrypoint()
def main():
    stats, md = analyze.remote()
    print(stats)
    (_results("rag") / "rag_analysis.txt").write_text(stats, encoding="utf-8")
    (_results("rag") / "rag_examples.md").write_text(md, encoding="utf-8")
    print("\nsaved rag_analysis.txt and rag_examples.md")