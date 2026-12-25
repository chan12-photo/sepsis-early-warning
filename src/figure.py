"""Draw AUPRC with 95% intervals for both hospitals from results/metrics.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import ROOT
from evaluate import MODELS

LABELS = {"icu_hours": "ICU hours only", "logistic": "Logistic regression",
          "xgboost": "XGBoost", "lstm": "LSTM", "gru": "GRU"}
PANELS = {"test": "Hospital A, held-out patients", "external": "Hospital B, never used in training"}
INK, MUTED, GRID, BLUE = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"

result = json.loads((ROOT / "results" / "metrics.json").read_text())
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True, sharey=True)
for ax, (part, title) in zip(axes, PANELS.items()):
    chance = result["data"][part]["positive_hours"] / result["data"][part]["hours"]
    ax.axvline(chance, color=MUTED, lw=1, ls=(0, (3, 3)))
    for row, model in enumerate(MODELS):
        value = result["metrics"][part][model]["auprc"]
        ax.plot(value["ci"], [row, row], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(value["mean"], row, "o", ms=8, color=BLUE, mec="white", mew=1.5)
        ax.annotate(f"{value['mean']:.3f}", (value["ci"][1], row), xytext=(7, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.text(chance, len(MODELS) - 0.42, f" random {chance:.3f}", color=MUTED, fontsize=8.5, va="center")
    ax.set_yticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
    ax.set_ylim(len(MODELS) - 0.2, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
top = max(v["auprc"]["ci"][1] for p in PANELS for v in result["metrics"][p].values())
axes[0].set_xlim(0, top * 1.18)
fig.supxlabel("Hourly AUPRC (dot: mean over seeds, line: 95% patient bootstrap interval)",
              color=MUTED, fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "results" / "auprc.png", dpi=200)
