"""Figures for the written report that are not made elsewhere.

Run from the project folder, after 06_compare_models.py:
    python python/12_report_figures.py
Output in results/report/:
    per_patient_heatmap.png    macro-F1 of every run on every held-out patient
    deconvolution_change.png   change in each patient's macro-F1 from adding CARD or STdeconvolve to the genes
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from oscc import RESULTS_DIR

OUT = RESULTS_DIR / "report"
OUT.mkdir(parents=True, exist_ok=True)
INK, BODY, MUTED, GRID = "#16202C", "#4A5563", "#646B76", "#D9D7CF"
FEATURES = {"expr": "Genes", "expr_card": "Genes + CARD", "expr_stdecon": "Genes + STdeconvolve",
            "card": "CARD alone", "stdecon": "STdeconvolve alone"}
MODELS = {"logreg": "logistic regression", "svm_rbf": "SVM (RBF)", "rf": "random forest",
          "gnn": "GNN (GraphSAGE)", "gat": "GNN (GAT)", "mlp": "MLP (GNN, no graph)"}
DECON_COLORS = {"expr_card": "#6a4ce2", "expr_stdecon": "#ee7fac"}  # CARD, STdeconvolve
PATIENTS = [f"P{i}" for i in range(1, 11)]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": BODY,
                     "xtick.color": BODY, "ytick.color": BODY, "savefig.dpi": 200})

per_patient = pd.read_csv(RESULTS_DIR / "model_comparison_per_patient.csv", index_col="patient").loc[PATIENTS]

# ---- per-patient heatmap ---------------------------------------------------
runs = [f"{f}_{m}" for f in FEATURES for m in MODELS if f"{f}_{m}" in per_patient]
values = per_patient[runs].T
values["Mean"] = values.mean(axis=1)
labels = []
for r in runs:
    model = next(m for m in sorted(MODELS, key=len, reverse=True) if r.endswith("_" + m))
    labels.append(f"{FEATURES[r[: -len(model) - 1]]}: {MODELS[model]}")

cmap = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#2a78d6", "#0b3a75"])
fig, ax = plt.subplots(figsize=(9.5, 0.32 * len(runs) + 1.2))
ax.imshow(values.values, cmap=cmap, vmin=0.1, vmax=0.95, aspect="auto")
for i in range(values.shape[0]):
    for j in range(values.shape[1]):
        v = values.iat[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if v > 0.62 else INK, fontweight="bold" if j == values.shape[1] - 1 else None)
ax.set_xticks(range(values.shape[1]), list(values.columns))
ax.set_yticks(range(len(runs)), labels)
ax.xaxis.tick_top()
ax.axvline(values.shape[1] - 1.5, color="white", lw=4)
previous = None
for i, r in enumerate(runs):  # white gap between feature sets
    group = labels[i].split(":")[0]
    if previous is not None and group != previous:
        ax.axhline(i - 0.5, color="white", lw=4)
    previous = group
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_xlabel("Macro-F1 on each held-out patient (always guessing edge: 0.23)", color=BODY)
fig.tight_layout()
fig.savefig(OUT / "per_patient_heatmap.png", bbox_inches="tight")
plt.close(fig)

# ---- change from adding deconvolution --------------------------------------
models = [m for m in ["logreg", "svm_rbf", "rf", "gnn"]
          if f"expr_{m}" in per_patient and any(f"{f}_{m}" in per_patient for f in DECON_COLORS)]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for i, m in enumerate(models):
    for j, (features, color) in enumerate(DECON_COLORS.items()):
        if f"{features}_{m}" not in per_patient:
            continue
        delta = per_patient[f"{features}_{m}"] - per_patient[f"expr_{m}"]
        y = i + (j - 0.5) * 0.36
        jitter = np.random.default_rng(i * 2 + j).uniform(-0.07, 0.07, len(delta))
        ax.scatter(delta, y + jitter, s=22, color=color, alpha=0.5, linewidths=0, zorder=2)
        ax.scatter([delta.mean()], [y], s=90, color=color, edgecolors="white", linewidths=1.5, zorder=3)
ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
ax.set_yticks(range(len(models)), [MODELS[m][0].upper() + MODELS[m][1:] for m in models], color=INK)
ax.invert_yaxis()
ax.set_xlabel("Change in macro-F1 against genes alone (small dot = one patient, large dot = mean)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.spines[["left", "top", "right"]].set_visible(False)
ax.tick_params(length=0)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, markersize=8, label=l)
                   for c, l in zip(DECON_COLORS.values(), ["+ CARD (9 cell types)", "+ STdeconvolve (12 groups)"])],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "deconvolution_change.png", bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT}")

# ---- LaTeX tables for the report -------------------------------------------
summary = pd.read_csv(RESULTS_DIR / "model_comparison.csv", index_col="run")


def f3(x):
    return f"{x:.3f}".lstrip("0") if x >= 0 else f"$-${abs(x):.3f}".replace("0.", ".", 1)


def cell(run, sd=True):
    if run not in summary.index:
        return "--"
    r = summary.loc[run]
    best = run == summary.macro_f1_mean.idxmax()
    mean = rf"\textbf{{{f3(r.macro_f1_mean)}}}" if best else f3(r.macro_f1_mean)
    return rf"{mean}\,$\pm$\,{r.macro_f1_sd:.2f}".replace("0.", ".", 1) if sd else mean


# Main table: models x feature sets (proportions alone without SD, to save space)
lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Model & Genes & +\,CARD & +\,STdecon. & CARD & STdecon. \\", r"\midrule"]
for m in ["logreg", "svm_rbf", "rf", "gnn"]:
    cells = [cell(f"{f}_{m}") for f in ["expr", "expr_card", "expr_stdecon"]]
    cells += [cell(f"{f}_{m}", sd=False) for f in ["card", "stdecon"]]
    lines.append(f"{MODELS[m][0].upper() + MODELS[m][1:]} & " + " & ".join(cells) + r" \\")
for m, name in [("mlp", r"\quad no graph (MLP)"), ("gat", r"\quad attention (GAT)")]:
    if f"expr_{m}" in summary.index:
        lines.append(f"{name} & {cell(f'expr_{m}')} & & & & \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "main_table.tex").write_text("\n".join(lines) + "\n")

# Appendix table: every run, every summary metric
lines = [r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"Features & Model & Macro-F1 & Median & Worst patient & Balanced acc. & Training macro-F1 \\",
         r"\midrule"]
previous = None
for f in FEATURES:
    for m in MODELS:
        run = f"{f}_{m}"
        if run not in summary.index:
            continue
        r = summary.loc[run]
        if previous is not None and f != previous:
            lines.append(r"\addlinespace")
        lines.append(f"{FEATURES[f] if f != previous else ''} & {MODELS[m]} & {cell(run)} & "
                     f"{f3(r.macro_f1_median)} & {r.macro_f1_worst.replace("0.", ".", 1)} & {f3(r.balanced_accuracy_mean)} & "
                     f"{f3(r.train_macro_f1_mean)} \\\\")
        previous = f
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "all_runs.tex").write_text("\n".join(lines) + "\n")
print("Wrote main_table.tex and all_runs.tex")
