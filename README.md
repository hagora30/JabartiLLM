<p align="center">
  <img src="docs/assets/banner.svg" alt="Jabarti — a 42M-parameter Arabic–English language model built from scratch, with retrieval over Egypt-domain sources" width="100%">
</p>

<p align="center">
  <b>Tokenizer → pretraining → LoRA instruction tuning → retrieval → streaming web app.</b><br>
  Every stage is implemented, trained and measured in this repository.
</p>

---

## At a glance

| Stage | What was built | Measured result |
| --- | --- | --- |
| **Model** | 8-layer GPT, 512-wide, 8 heads, 1,024-token context, written from scratch in PyTorch ([model card](https://huggingface.co/hagora-30/jabarti-42m)) | **42.1M parameters** |
| **Tokenizer** | 32k byte-pair vocabulary trained on the bilingual corpus | **1.43** tokens/word in Arabic, **1.44** in English |
| **Pretraining** | 729.6M tokens (7.05M documents), 4 epochs, bf16 on one A100 | held-out loss **3.55** (perplexity 34.8) |
| **Instruction tuning** | Hand-written LoRA on 57,488 Q&A pairs | answer perplexity **33.2 → 10.7** |
| **Retrieval** | multilingual-e5-small over 96,487 Egypt-domain chunks | recall@5 **94.1%** |
| **Controlled RAG experiment** | closed-book vs retrieval-augmented, same base, same data, unseen articles | **−17%** answer bits/byte (**−31%** on factual questions) |
| **Decoding** | 3-gram repeat guard | looping answers **7.0% → 0.0%** |

All figures are recorded in [`docs/results.json`](docs/results.json), which also drives the *Evidence* page of the web app. Limitations are listed [below](#limitations-and-negative-results), next to the wins.

## See it work

The web app runs the real checkpoints and the real retrieval index. Answers stream token by token; **Compare** mode asks the closed-book and retrieval-augmented models the same question; every answer sits beside the three passages the model was given and the exact prompt it received.

<p align="center"><img src="docs/screenshots/demo.gif" alt="Screen recording of the Jabarti web app answering a question in Compare mode" width="86%"></p>

| Compare mode | Passages and exact prompt |
| --- | --- |
| <img src="docs/screenshots/02-compare-arabic.png" alt="Compare mode: closed-book and with-sources answers side by side" width="480"> | <a href="docs/screenshots/03-sources-and-prompt.png"><img src="docs/screenshots/03-sources-and-prompt-readme.png" alt="The exact prompt sent to the model, including closed-book and with-sources prompts" width="480"></a> |
| **English, with sources** | **A failure case, left in on purpose** |
| <img src="docs/screenshots/04-with-sources-english.png" alt="English question answered with retrieved sources" width="480"> | <img src="docs/screenshots/05-failure-case.png" alt="A question where retrieval missed and the answers are wrong" width="480"> |

<sub>Screenshots and the recording are produced by [`tools/capture_demo.py`](tools/capture_demo.py), which drives the running app, refuses to run against the mock backend, and records whatever the model actually outputs. Questions come from articles held out of fine-tuning.</sub>

## How it works

```mermaid
flowchart LR
    A[Bilingual corpus<br/>729.6M tokens] --> B[32k BPE tokenizer]
    B --> C[Pretraining<br/>42M GPT · 4 epochs]
    C --> D[LoRA tuning<br/>57k Q&A pairs]
    C --> E[LoRA tuning with<br/>retrieved passages]
    F[(96k chunks<br/>e5-small index)] -.top-3 passages.-> E
    D --> G[Closed-book model]
    E --> H[Retrieval-augmented model]
```

```mermaid
flowchart LR
    U[Browser UI<br/>vanilla JS] -- POST /api/ask --> S[FastAPI]
    S -- Server-sent events --> U
    S --> R[Retriever<br/>e5-small + numpy search]
    S --> M[Engine<br/>greedy decode + KV cache<br/>3-gram repeat guard]
    R --> M
    M --> W[(closedbook.pt · rag.pt)]
```

The retrieval-augmented model is trained on prompts built exactly the way the app builds them (three passages of up to 180 tokens each, a language-matched header, then the question), so there is no train/serve mismatch.

## Results

### Pretraining
729,562,657 training tokens from 7,053,893 documents; 4 epochs (12,712 steps), effective batch 224 sequences of 1,024 tokens, learning rate 6e-4 with cosine decay, bf16 autocast on one A100-40GB. Held-out loss at the last evaluation: **3.5497** (perplexity 34.8) on 11.7M unseen tokens.

![Pretraining summary: four epochs, 729.6 million tokens, final held-out loss 3.5497 and perplexity 34.8](docs/charts/pretraining-summary.png)

### Tokenizer
Tokens per word on 3,000 Arabic and 3,000 English texts (lower is better):

| Tokenizer | Vocabulary | Arabic | English |
| --- | ---: | ---: | ---: |
| **Jabarti** | **32,000** | **1.43** | **1.44** |
| AraGPT2-base | 64,000 | 1.40 | 2.48 |
| BLOOM-560m | 250,680 | 1.56 | 1.39 |
| XLM-RoBERTa-base | 250,002 | 1.76 | 1.55 |
| Qwen2.5-0.5B | 151,665 | 2.27 | 1.46 |
| GPT-2 | 50,257 | 5.80 | 1.43 |

![Arabic and English tokens per word across six tokenizers, with Jabarti highlighted](docs/charts/tokenizer-fertility.png)

No other tokenizer is near the top in both languages, and the embedding matrix stays at 16M parameters instead of 78M (Qwen-sized vocabulary). *Caveat:* the test text is Egypt-focused Q&A, close to this tokenizer's training domain.

### Instruction tuning (LoRA)
**Rank ablation** — best held-out answer loss, 15 epochs each, identical data and schedule:

| LoRA rank | Trainable params | Best eval loss |
| ---: | ---: | ---: |
| 8 | 0.26M | 2.5449 |
| 16 | 0.52M | 2.4945 |
| 64 | 2.10M | 2.4031 |
| **256** | 8.39M | **2.3585** |

![Best held-out answer loss across four LoRA ranks after 15 epochs](docs/charts/finetune-rank-ablation.png)

Rank mattered more than training length: rank 256 at 15 epochs (≈ $0.8 of compute) finished at 2.361, ahead of rank 64 at 100 epochs (≈ $5.6), which bottomed out near epoch 50 at 2.3823 and ended at 2.3908.

**Base vs fine-tuned** (rank 256, all 6,379 held-out pairs, answer tokens only):

| | Loss | Perplexity | Bits/byte |
| --- | ---: | ---: | ---: |
| Pretrained base | 3.5023 | 33.19 | 0.768 |
| **Fine-tuned** | **2.3672** | **10.67** | **0.519** |
| Fine-tuned, *clean subset* (6,066 rows with no train overlap) | 2.3930 | 10.95 | 0.526 |
| Arabic only (4,976 rows) | 2.3003 | 9.98 | 0.461 |
| English only (1,403 rows) | 2.5923 | 13.36 | 0.833 |

A zero-shot **Qwen2.5-0.5B-Instruct** scores 0.811 bits/byte on the same rows (Arabic 0.805, English 0.845). That is an in-domain comparison — Jabarti was tuned on this question style and Qwen was not — so it shows what a small specialist can do on a narrow task, not general ability.

### Retrieval
Dense retrieval with `multilingual-e5-small` (Arabic spelling normalised) over 96,487 chunks; a hit means a retrieved chunk comes from the correct source article. 6,000 random questions, retriever untrained:

| | Recall@1 | @3 | @5 | @10 |
| --- | ---: | ---: | ---: | ---: |
| All | 59.9 | 86.9 | **94.1** | 97.7 |
| Arabic | 53.6 | 84.9 | 93.3 | 97.4 |
| English | 91.3 | 96.6 | 98.1 | 99.2 |

![Retrieval recall at top 1, 3, 5, and 10 across 6,000 questions](docs/charts/retrieval-recall.png)

### Controlled RAG experiment
1,500 articles were held out entirely. Two models start from the same pretrained weights and train on the same remaining articles with identical settings; one sees the question only, the other sees the question plus the top-3 retrieved passages. Evaluation: 4,840 questions from the unseen articles, answer bits/byte (lower is better).

| Question type | Rows | Closed-book | With sources | Change |
| --- | ---: | ---: | ---: | ---: |
| **All** | 4,840 | 0.520 | **0.434** | −17% |
| Factual | 1,497 | 0.474 | **0.325** | −31% |
| Temporal | 1,529 | 0.416 | **0.301** | −28% |
| Analytical | 1,498 | 0.573 | 0.527 | −8% |
| Synthesis | 226 | 0.668 | 0.594 | −11% |
| Unanswerable | 90 | 0.093 | 0.102 | no gain |

Retrieval found the right article in the top 3 for 81.0% of these questions. Where it did, the gain is 19% (0.518 → 0.421); where it missed, the model is still slightly better (0.531 → 0.502). Retrieval helps most when the answer is a short explicit fact in the passage.

### Decoding
Greedy decoding looped on 7.0% of 200 held-out answers. Forbidding any repeated 3-token sequence removed every loop (0 of 200) with answer overlap unchanged (token-F1 45.5 → 46.3, within noise). A 6-token window still left 3.0% looping.

## Limitations and negative results

- **Retrieval similarity cannot flag unanswerable questions.** AUROC 0.68 overall (Arabic 0.71, English 0.57); a similarity gate would catch 26% of unanswerable Arabic questions at the cost of refusing 10% of answerable ones, so none is used.
- **The evaluation split overlaps training.** 4.9% of eval rows (313 of 6,379) repeat a training question or answer, and 198 of 1,959 eval titles also appear in training; the fine-tuned model scores far better on those rows (loss 1.38 vs 2.39). Headline numbers therefore also report the clean subset, and the RAG experiment uses its own article-level split.
- **"Unanswerable" labels are noisy** — some are answered by another chunk of the same article — so refusal behaviour was not used to compare models.
- **The RAG reference answers come from the same text the retriever returns,** so context is unusually informative. Bits/byte rewards matching the reference wording; it does not measure factual correctness.
- **It is a 42M-parameter model.** It writes fluent text that can be wrong. Analytical and synthesis questions improve far less with retrieval, retrieval misses can make answers worse, and the pretrained base may have seen some of the held-out articles' text.

## Run it

```bash
pip install -e .                                   # the jabarti_llm package
pip install -r app/requirements.txt                # web app dependencies
python app/scripts/download_assets.py              # checkpoints (Hugging Face) + retrieval index (Modal volume)
python -m app                                      # http://127.0.0.1:8000
```

`python -m app --mock` starts the interface with a placeholder backend for front-end work; it is clearly labelled in the UI and the capture tool refuses to record it. Tests (no GPU or weights needed): `pytest tests`.

### Docker

The image contains the app and model code. Download the model checkpoints and retrieval files into `app/assets/` first, then build and run the CPU container:

```bash
python app/scripts/download_assets.py
docker compose up --build
```

The app is available at `http://localhost:8000`. The assets are mounted read-only from the host, and the Hugging Face embedding model uses a persistent Docker volume cache.

## Repository layout

| Folder | Contents |
| --- | --- |
| `app/` | FastAPI backend and web interface |
| `jabarti_llm/` | Model, tokenizer, data, retrieval and training package |
| `train/` | Local pretraining and fine-tuning entry points |
| `cloud/` | Modal data, training, RAG and upload jobs |
| `evaluation/` | Model comparisons, tokenizer, retrieval and decoding evaluations |
| `tools/` | Dataset utilities, Trackio helpers, demo capture and migration script |
| `results/` | Experiment logs, tables and generated plots |
| `docs/` | README assets, screenshots and historical project notes |
| `archive/run1/` | Superseded first-run scripts and comparisons |

## Reproduce the experiments

| Experiment | Command |
| --- | --- |
| Pack pretraining data | `modal run cloud/modal_build_data.py` |
| Pretrain (4 epochs) | `modal run --detach cloud/modal_pretrain.py --epochs 4` |
| LoRA rank ablation | `modal run cloud/modal_finetune.py --ranks 8,16,64,256 --epochs 15` |
| Base vs fine-tuned | `python evaluation/compare_base_vs_finetuned.py --base-checkpoint … --finetuned-checkpoint …` |
| Per-language, leakage, bits/byte | `python evaluation/eval_breakdown.py --base-checkpoint … --finetuned-checkpoint …` |
| Tokenizer comparison | `python evaluation/tokenizer_fertility.py` |
| Qwen baseline | `modal run evaluation/baseline_qwen.py` |
| Retrieval recall | `modal run evaluation/modal_rag_retrieval.py` |
| Controlled RAG experiment | `modal run cloud/modal_rag.py --stage prep`, then `--stage train`, then `--stage eval` |
| Decoding study | `modal run evaluation/modal_decoding_eval.py` |

## Data and attribution

Text and question–answer pairs come from the public [`bakrianoo/jabarti-llm-dataset`](https://huggingface.co/datasets/bakrianoo/jabarti-llm-dataset) on Hugging Face; check its license before redistributing weights or data derived from it. The model code, training runs, evaluation, retrieval experiments and this interface were built for this project. The name honours ʿAbd al-Raḥmān al-Jabartī, the Egyptian chronicler of the late 18th and early 19th centuries.

