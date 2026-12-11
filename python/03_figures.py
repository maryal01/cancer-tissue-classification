"""Step 5 (Python): figures for one run of 02_train_eval.py.

Run from the project folder, for example:
    python python/03_figures.py expr_logreg
    python python/03_figures.py expr_logreg --samples sample_1 sample_7

Writes PNG files into results/<run name>/
    confusion_matrix.png   pooled over all held-out patients, row-normalised
    per_patient_f1.png     macro-F1 for each held-out patient
    map_<sample>.png       supplied vs predicted labels on the tissue
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from oscc import CLASSES, RESULTS_DIR

# One fixed colour per region, used in every figure.
REGION_COLORS = {"core": "#2a78d6", "edge": "#eb6834", "transitory": "#1baf7a"}
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})

parser = argparse.ArgumentParser()
parser.add_argument("run", help="folder name inside results/, e.g. expr_logreg")
parser.add_argument("--samples", nargs="*", help="samples to map (default: best and worst patient)")
args = parser.parse_args()

run_dir = RESULTS_DIR / args.run
predictions = pd.read_csv(run_dir / "predictions.csv", index_col="spot")
metrics = pd.read_csv(run_dir / "metrics.csv")

# ---- confusion matrix: each row shows where spots of one true region ended up ----
counts = confusion_matrix(predictions["true"], predictions["predicted"], labels=CLASSES)
fractions = counts / counts.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(4.2, 3.6))
image = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{fractions[i, j]:.2f}\n(n={counts[i, j]})", ha="center", va="center",
                fontsize=8, color="white" if fractions[i, j] > 0.55 else INK)
ax.set_xticks(range(len(CLASSES)), CLASSES)
ax.set_yticks(range(len(CLASSES)), CLASSES)
ax.set_xlabel("Predicted region")
ax.set_ylabel("Supplied region")
ax.set_title(f"{args.run}: held-out patients pooled", fontsize=10)
ax.spines[:].set_visible(False)
fig.colorbar(image, ax=ax, label="Fraction of supplied region", fraction=0.046)
fig.savefig(run_dir / "confusion_matrix.png")
plt.close(fig)

# ---- macro-F1 per held-out patient, in patient order ----
metrics = metrics.sort_values("patient", key=lambda p: p.str[1:].astype(int))
mean_f1 = metrics["macro_f1"].mean()

fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.bar(metrics["patient"], metrics["macro_f1"], width=0.6, color=REGION_COLORS["core"])
ax.axhline(mean_f1, color=MUTED, linewidth=1, linestyle="--")
ax.text(len(metrics) - 0.45, mean_f1, f"mean {mean_f1:.2f}", va="center", fontsize=8, color=MUTED)
ax.set_ylim(0, 1)
ax.set_xlabel("Held-out patient")
ax.set_ylabel("Macro-F1")
ax.set_title(f"{args.run}: performance on each held-out patient", fontsize=10)
fig.savefig(run_dir / "per_patient_f1.png")
plt.close(fig)

# ---- tissue maps: supplied labels, predicted labels, and where they disagree ----
if args.samples:
    samples = args.samples
else:
    sample_of = predictions.drop_duplicates("patient").set_index("patient")["sample"]
    ranked = metrics.sort_values("macro_f1")["patient"]
    samples = [sample_of[ranked.iloc[-1]], sample_of[ranked.iloc[0]]]

for sample in samples:
    spots = predictions[predictions["sample"] == sample].dropna(subset=["x", "y"])
    wrong = spots["true"] != spots["predicted"]
    patient = spots["patient"].iloc[0]
    f1 = metrics.set_index("patient").loc[patient, "macro_f1"]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
    for ax, column, title in zip(axes, ["true", "predicted"], ["Supplied labels", "Predicted labels"]):
        ax.scatter(spots["x"], spots["y"], s=5, linewidths=0, c=spots[column].map(REGION_COLORS))
        ax.set_title(title, fontsize=10)
    axes[2].scatter(spots["x"][~wrong], spots["y"][~wrong], s=5, linewidths=0, c=GRID)
    axes[2].scatter(spots["x"][wrong], spots["y"][wrong], s=5, linewidths=0, c=INK)
    axes[2].set_title(f"Misclassified spots ({wrong.mean():.0%})", fontsize=10)

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()  # image coordinates start at the top-left
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=r)
               for r, c in REGION_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{args.run}: {patient} ({sample}) held out, macro-F1 {f1:.2f}", fontsize=10)
    fig.savefig(run_dir / f"map_{sample}.png")
    plt.close(fig)

print(f"Saved figures to {run_dir}")
