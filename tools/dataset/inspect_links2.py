import collections
import re

from datasets import load_dataset

REPO = "bakrianoo/jabarti-llm-dataset"
norm = lambda t: re.sub(r"[\W_]+", " ", str(t).casefold()).strip()

ft_tr = load_dataset(REPO, "finetune", split="train")
ft_ev = load_dataset(REPO, "finetune", split="eval")
tr_ids, ev_ids = set(ft_tr["source_article_id"]), set(ft_ev["source_article_id"])
print(f"source_article_id overlap, train vs eval: {len(tr_ids & ev_ids)} "
      f"(train {len(tr_ids)}, eval {len(ev_ids)})")

by_title = collections.defaultdict(lambda: [set(), set()])
for t, i in zip(ft_tr["article_title"], ft_tr["source_article_id"]):
    by_title[norm(t)][0].add(i)
for t, i in zip(ft_ev["article_title"], ft_ev["source_article_id"]):
    by_title[norm(t)][1].add(i)
shared = [(t, a, b) for t, (a, b) in by_title.items() if a and b]
print(f"\nTitles present in BOTH train and eval: {len(shared)}")
for t, a, b in shared[:5]:
    print(f"  '{t[:60]}'  train ids {sorted(a)[:2]}  eval ids {sorted(b)[:2]}")

print("\nUnanswerable examples (train):")
shown = 0
for r in ft_tr:
    if r["type"] == "unanswerable":
        print("  Q:", r["question"][:140]); print("  A:", r["answer"][:200]); shown += 1
        if shown == 3:
            break

pair_ids, article_ids, examples = set(), set(), []
for r in load_dataset(REPO, "pretrain", split="phase2_train", streaming=True):
    pair_ids.add(str(r["pair_id"])); article_ids.add(str(r["article_id"]))
    if len(examples) < 4:
        examples.append((r["record_id"], r["article_id"], r["pair_id"]))
print("\nphase2_train sample (record_id, article_id, pair_id):")
for e in examples:
    print("  ", e)

def hit(ids, pool):
    return sum(i in pool for i in ids) / max(1, len(ids))

num = lambda ids: {i.split("#")[-1] for i in ids}
for name, ids in (("train", tr_ids), ("eval", ev_ids)):
    print(f"\n[{name}] source_article_id found as pair_id: {100*hit(ids, pair_ids):.1f}%  "
          f"as article_id: {100*hit(ids, article_ids):.1f}%  "
          f"numeric part as article_id: {100*hit(num(ids), article_ids):.1f}%")