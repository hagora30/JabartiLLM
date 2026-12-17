"""Replay a training log into a LOCAL Trackio dashboard (localhost).

    python replay_to_trackio.py pretrain_modal.log
    trackio show --project jabarti-pretrain-local

Each call MERGES the log into replay_cache.json, so partial captures from
`modal app logs` accumulate into one full curve. Re-run it to refresh.
"""
import json
import re
import sys
from pathlib import Path

import trackio

PROJECT = "jabarti-pretrain-local"
CACHE = Path("replay_cache.json")
TRAIN = re.compile(r"step\s+(\d+)\s+loss\s+([\d.]+)\s+lr\s+([\d.eE+-]+)")
EVAL = re.compile(r"step\s+(\d+)\s+eval_loss\s+([\d.]+)")

path = sys.argv[1] if len(sys.argv) > 1 else "pretrain.log"
text = open(path, encoding="utf-8", errors="replace").read()

rows = {int(k): v for k, v in json.loads(CACHE.read_text()).items()} if CACHE.exists() else {}
for m in TRAIN.finditer(text):
    rows.setdefault(int(m[1]), {}).update(
        train_loss=float(m[2]), learning_rate=float(m[3]))
for m in EVAL.finditer(text):
    rows.setdefault(int(m[1]), {})["eval_loss"] = float(m[2])
CACHE.write_text(json.dumps(rows))

try:
    trackio.delete_project(PROJECT, force=True)  # avoid duplicate runs
except Exception:
    pass

trackio.init(project=PROJECT, name="pretrain")
for step in sorted(rows):
    trackio.log(rows[step], step=step)
trackio.finish()
print(f"{len(rows)} steps in dashboard (latest: step {max(rows) if rows else 0}). "
      f"Run: trackio show --project {PROJECT}")