import re
import csv
from pathlib import Path
from collections import OrderedDict

import matplotlib.pyplot as plt

LOG_FILE = Path("training_logs.txt")

text = LOG_FILE.read_text(encoding="utf-8", errors="replace")

# Remove ANSI escape sequences
text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)

# Extract progress loss and learning rate
progress_pattern = re.compile(
    r"\|\s*(\d+)/25700\b.*?"
    r"loss=([0-9]+(?:\.[0-9]+)?),\s*"
    r"lr=([0-9.eE+-]+)",
    re.DOTALL
)

# Keep the last record for each step to remove tqdm duplicates
progress_data = OrderedDict()

for match in progress_pattern.finditer(text):
    step = int(match.group(1))
    loss = float(match.group(2))
    lr = float(match.group(3))

    progress_data[step] = {
        "step": step,
        "progress_loss": loss,
        "learning_rate": lr,
    }

# Extract evaluation loss
eval_pattern = re.compile(
    r"step\s+(\d+)\s+eval_loss\s+([0-9.]+)"
)

eval_data = {}

for match in eval_pattern.finditer(text):
    step = int(match.group(1))
    loss = float(match.group(2))
    eval_data[step] = loss

# Save progress metrics
with open("training_metrics.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["step", "progress_loss", "learning_rate"]
    )
    writer.writeheader()
    writer.writerows(progress_data.values())

# Save evaluation metrics
with open("eval_metrics.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["step", "eval_loss"])

    for step, loss in sorted(eval_data.items()):
        writer.writerow([step, loss])

# Plot
steps = [x["step"] for x in progress_data.values()]
losses = [x["progress_loss"] for x in progress_data.values()]

eval_steps = sorted(eval_data.keys())
eval_losses = [eval_data[s] for s in eval_steps]

plt.figure(figsize=(14, 7))

plt.plot(
    steps,
    losses,
    alpha=0.25,
    linewidth=0.7,
    label="Training Progress Loss"
)

# Rolling average for smoother visualization
window = 100

if len(losses) >= window:
    rolling = [
        sum(losses[i-window+1:i+1]) / window
        for i in range(window - 1, len(losses))
    ]

    plt.plot(
        steps[window-1:],
        rolling,
        linewidth=2,
        label="100-step Moving Average"
    )

plt.plot(
    eval_steps,
    eval_losses,
    marker="o",
    markersize=3,
    linewidth=2,
    label="Evaluation Loss"
)

plt.xlabel("Training Steps")
plt.ylabel("Loss")
plt.title("Jabarti LLM - Fine-tuning Loss Curves")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("loss_curves.png", dpi=300)
plt.close()

print("Extraction completed!")
print(f"Progress records: {len(progress_data)}")
print(f"Evaluation records: {len(eval_data)}")
print(f"Last progress step: {max(progress_data.keys(), default=0)}")
print(f"Last evaluation step: {max(eval_data.keys(), default=0)}")
print(f"First evaluation loss: {next(iter(eval_data.values()), 'N/A')}")
print(f"Last evaluation loss: {eval_data[max(eval_data.keys())] if eval_data else 'N/A'}")

print("\nGenerated files:")
print("- training_metrics.csv")
print("- eval_metrics.csv")
print("- loss_curves.png")
