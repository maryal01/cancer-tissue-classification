"""Figures sized for the 7-minute presentation (1920 x 1080 slides).

Run from the project folder after 06_compare_models.py, 07 and 09:
    python python/10_slide_figures.py --best expr_logreg

Each figure is drawn at the size it is shown on a slide (figure inches = slide
pixels / 100, saved at 200 dpi), with text at 18 pt or more, so every label is at
least 24 px on the slide. Titles and legends live on the slides themselves.

Writes into results/slides/
    decon_pathology.png, decon_card.png, decon_stdecon.png   sample_2 maps, no text
    top_genes.png              top logistic-regression genes per class
    feature_sets.png           change in macro-F1 from adding CARD or STdeconvolve, per patient
    confusion.png              pooled confusion matrix of the --best run
    worst_true.png, worst_predicted.png   the worst patient of the --best run, no text
"""

import argparse

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oscc import CLASSES, DATASET_PATH, RESULTS_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--best", default="expr_logreg", help="run shown in the confusion matrix and maps")
parser.add_argument("--sample", default="sample_2", help="sample for the deconvolution maps")
args = parser.parse_args()

OUT = RESULTS_DIR / "slides"
OUT.mkdir(parents=True, exist_ok=True)
CLASS_COLORS = {"core": "#2a78d6", "edge": "#eb6834", "transitory": "#1baf7a"}
FEATURE_COLORS = {"expr_card": "#6a4ce2", "expr_stdecon": "#ee7fac"}  # CARD, STdeconvolve
MODEL_NAMES = {"logreg": "Logistic regression", "svm_rbf": "SVM (RBF)", "rf": "Random forest", "gnn": "GNN"}
INK, BODY, MUTED, GRID, PAPER = "#16202C", "#4A5563", "#646B76", "#D9D7CF", "#F7F6F2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 18, "text.color": INK, "axes.labelcolor": BODY, "axes.edgecolor": GRID,
    "xtick.color": BODY, "ytick.color": BODY, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
    "savefig.transparent": True,
})
obs = ad.read_h5ad(DATASET_PATH, backed="r").obs[["sample", "patient", "region", "pathology", "x", "y"]].copy()
for col in ["sample", "patient", "region", "pathology"]:
    obs[col] = obs[col].astype(str)


def spot_map(values, path, cmap=None, colors=None, size=(3.0, 3.46)):
    """Spots of one sample, no text: colours given, or values on a 0-1 colour scale."""
    fig, ax = plt.subplots(figsize=size)
    s = obs.loc[values.index]
    if colors is not None:
        ax.scatter(s["x"], s["y"], c=colors.tolist(), s=7, linewidths=0)
    else:
        ax.scatter(s["x"], s["y"], c=values, cmap=cmap, vmin=0, vmax=1, s=7, linewidths=0)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


# ---------------------------------------------------------------- deconvolution maps
spots = obs[obs["sample"] == args.sample]
st = pd.read_csv(RESULTS_DIR / "stdeconvolve" / "group_proportions.csv", index_col="spot")
card = pd.read_csv(RESULTS_DIR / "card" / f"{args.sample}_CARD_proportions.csv", index_col="barcode")
card.index = args.sample + "_" + card.index
shown = spots.index.intersection(card.index)
epithelial = ["Activated basal", "Differentiated", "Inflammatory", "Partial-EMT", "Normal mucosa"]
spot_map(spots.loc[shown, "pathology"], OUT / "decon_pathology.png",
         colors=np.where(spots.loc[shown, "pathology"] == "SCC", "#2a78d6", "#D9D7CF"))
spot_map(card.loc[shown, "Malignant"], OUT / "decon_card.png", cmap="Blues")
spot_map(st.loc[shown, epithelial].sum(axis=1), OUT / "decon_stdecon.png", cmap="Blues")

# ---------------------------------------------------------------- top genes
fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.9))
for ax, c in zip(axes, CLASSES):
    t = pd.read_csv(RESULTS_DIR / "feature_importance" / f"genes_{c}.csv", index_col="gene").head(8).iloc[::-1]
    ax.barh(range(len(t)), t["mean_coef"], xerr=t["sd"], color=CLASS_COLORS[c], height=0.68,
            error_kw={"ecolor": MUTED, "elinewidth": 1.2, "capsize": 0})
    ax.set_yticks(range(len(t)), t.index, fontstyle="italic", fontsize=19, color=INK)
    ax.set_xlim(0, 0.095)
    ax.set_xticks([0, 0.04, 0.08])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
fig.supxlabel("Mean coefficient over the 10 folds (line = SD)", fontsize=18, color=BODY, y=0.0)
fig.tight_layout(w_pad=2.5)
fig.savefig(OUT / "top_genes.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- feature sets: per-patient change
per_patient = pd.read_csv(RESULTS_DIR / "model_comparison_per_patient.csv", index_col="patient")
models = [m for m in MODEL_NAMES if f"expr_{m}" in per_patient
          and any(f"{f}_{m}" in per_patient for f in FEATURE_COLORS)]
fig, ax = plt.subplots(figsize=(8.6, 5.2))
rows = []
for i, m in enumerate(models):
    for j, (features, color) in enumerate(FEATURE_COLORS.items()):
        run = f"{features}_{m}"
        if run not in per_patient:
            continue
        delta = per_patient[run] - per_patient[f"expr_{m}"]
        y = i + (j - 0.5) * 0.36
        jitter = np.random.default_rng(i * 2 + j).uniform(-0.07, 0.07, len(delta))
        ax.scatter(delta, y + jitter, s=40, color=color, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter([delta.mean()], [y], s=170, color=color, edgecolors=PAPER, linewidths=2, zorder=3)
        rows.append((m, features, delta.mean()))
ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (3, 3)), zorder=1)
ax.set_yticks(range(len(models)), [MODEL_NAMES[m] for m in models], color=INK)
ax.invert_yaxis()
lim = max(0.1, np.ceil(np.nanmax(np.abs([
    (per_patient[f"{f}_{m}"] - per_patient[f"expr_{m}"]).abs().max()
    for m in models for f in FEATURE_COLORS if f"{f}_{m}" in per_patient] or [0.1])) * 20) / 20)
ax.set_xlim(-lim, lim)
ax.set_xlabel("Change in macro-F1 vs gene expression alone", color=BODY)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.spines[["left", "bottom"]].set_visible(False)
ax.tick_params(length=0)
fig.savefig(OUT / "feature_sets.png", bbox_inches="tight")
plt.close(fig)
print(pd.DataFrame(rows, columns=["model", "added", "mean_change"]).round(3).to_string(index=False))

# ---------------------------------------------------------------- confusion matrix of the best run
pred = pd.read_csv(RESULTS_DIR / args.best / "predictions.csv", index_col="spot")
counts = pd.crosstab(pred["true"], pred["predicted"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
share = counts.div(counts.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(6.2, 5.0))
ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        v = share.iat[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=24, fontweight="semibold",
                color="white" if v > 0.5 else INK)
ax.set_xticks(range(3), CLASSES)
ax.set_yticks(range(3), CLASSES)
ax.set_xlabel("Predicted", color=BODY)
ax.set_ylabel("Pathologist", color=BODY)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.savefig(OUT / "confusion.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- worst patient of the best run
metrics = per_patient[args.best]
worst = metrics.idxmin()
p = pred[pred["patient"] == worst]
spot_map(p["true"], OUT / "worst_true.png", colors=p["true"].map(CLASS_COLORS), size=(4.0, 3.6))
spot_map(p["predicted"], OUT / "worst_predicted.png", colors=p["predicted"].map(CLASS_COLORS), size=(4.0, 3.6))
print(f"{args.best}: worst patient {worst} ({p['sample'].iloc[0]}), macro-F1 {metrics.min():.3f}; "
      f"{(p['true'] != p['predicted']).mean():.0%} of its spots misclassified")
print(f"Saved {OUT}")
