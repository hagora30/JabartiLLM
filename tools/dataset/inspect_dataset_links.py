import collections
import itertools
import re

from datasets import load_dataset

REPO = "bakrianoo/jabarti-llm-dataset"


def norm(t):
    return re.sub(r"[\W_]+", " ", str(t).casefold()).strip()


ft_tr = load_dataset(REPO, "finetune", split="train")
ft_ev = load_dataset(REPO, "finetune", split="eval")
print("finetune columns:", ft_tr.column_names)
for name, ds in (("train", ft_tr), ("eval", ft_ev)):
    print(f"\n[{name}] rows={len(ds)}  types={dict(collections.Counter(ds['type']))}")
    print(f"[{name}] difficulty={dict(collections.Counter(ds['difficulty']))}")
    print(f"[{name}] unique source articles={len(set(ds['source_article_id']))}")
    print(f"[{name}] example ids:", ds["source_article_id"][:3], "| qa_id:", ds["qa_id"][:2])

tr_titles = {norm(t) for t in ft_tr["article_title"]}
ev_titles = {norm(t) for t in ft_ev["article_title"]}
print(f"\nArticle-title overlap between finetune train and eval: "
      f"{len(tr_titles & ev_titles)} of {len(ev_titles)} eval titles")

for split in ("phase2_eval", "phase2_train"):
    ds = load_dataset(REPO, "pretrain", split=split, streaming=True)
    rows = list(itertools.islice(ds, 3))
    print(f"\n[{split}] columns:", list(rows[0].keys()))
    for r in rows:
        print("  record_id:", r["record_id"], "| page_id:", r.get("page_id"),
              "| lang:", r["language"], "| src:", r["ds_source"])
        print("  text[:160]:", r["text"][:160].replace("\n", " "))

# Can eval questions' source articles be found in phase2_eval by title?
p2 = load_dataset(REPO, "pretrain", split="phase2_eval", streaming=True)
texts = [(r["record_id"], norm(r["text"][:300])) for r in p2]
sample = list(dict.fromkeys(norm(t) for t in ft_ev["article_title"]))[:60]
found = sum(any(t in body for _, body in texts) for t in sample)
print(f"\nOf {len(sample)} sampled eval article titles, {found} appear near the start "
      f"of a phase2_eval chunk ({len(texts)} chunks scanned).")