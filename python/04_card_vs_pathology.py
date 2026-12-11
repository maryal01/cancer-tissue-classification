"""Part 1 (Python): compare CARD cell-type proportions with the pathology labels.

Run from the project folder after R/02_run_card.R:
    python python/04_card_vs_pathology.py

Writes into results/card/
    composition_by_pathology.csv  mean proportion of each cell type per pathology label
    composition_by_region.csv     the same per region (core / edge / transitory / nc)
    agreement_by_sample.csv       per sample: mean malignant share in SCC and stroma, and
                                  AUROC of each proportion for the label it should mark
    card_composition.png          stacked bars of the grouped composition

If data/processed/card_alternative/ exists (CARD run on raw counts rebuilt from the
SCT model, with the reference rescaled by cell size), its malignant shares are added for comparison.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from oscc import PROCESSED_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "card"
OUT.mkdir(parents=True, exist_ok=True)
ALTERNATIVE = PROCESSED_DIR / "card_alternative"

# Nine reference types folded into five groups for the figure.
GROUPS = {
    "Malignant": ["Malignant"],
    "Fibroblast": ["Fibroblast"],
    "Immune": ["T cell", "B cell", "Macrophage", "Dendritic", "Mast"],
    "Endothelial": ["Endothelial"],
    "Myocyte": ["myocyte"],
}
GROUP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # fixed categorical order
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"
STROMA = ["Lymphocyte Negative Stroma", "Lymphocyte Positive Stroma"]

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})

frames = []
for sample_dir in sorted(PROCESSED_DIR.glob("sample_*"), key=lambda d: int(d.name.split("_")[1])):
    card = pd.read_csv(sample_dir / "card_proportions.csv", index_col="barcode")
    meta = pd.read_csv(sample_dir / "meta.csv", index_col="barcode").loc[card.index]
    frame = pd.concat([meta[["sample", "pathology", "region"]], card], axis=1)
    alt_file = ALTERNATIVE / f"{sample_dir.name}.csv"
    if alt_file.exists():
        alt = pd.read_csv(alt_file, index_col="barcode")
        frame["Malignant_alt"] = alt["Malignant"].reindex(card.index)
    frames.append(frame)

spots = pd.concat(frames)
spots["pathology"] = spots["pathology"].fillna("Unlabelled")
cell_types = [c for cols in GROUPS.values() for c in cols]
for group, cols in GROUPS.items():
    spots[f"group:{group}"] = spots[cols].sum(axis=1)
extra = ["Malignant_alt"] if "Malignant_alt" in spots else []

# ---- mean composition per pathology label and per region ----
by_path = spots.groupby("pathology")[cell_types + extra].mean()
by_path.insert(0, "n_spots", spots["pathology"].value_counts())
by_path.sort_values("n_spots", ascending=False).round(3).to_csv(OUT / "composition_by_pathology.csv")
by_region = spots.groupby("region")[cell_types + extra].mean()
by_region.insert(0, "n_spots", spots["region"].value_counts())
by_region.round(3).to_csv(OUT / "composition_by_region.csv")


# ---- per-sample agreement: does each proportion rank its own tissue highest? ----
def auroc(score, is_label):
    return roc_auc_score(is_label, score) if 0 < is_label.sum() < len(is_label) else np.nan


rows = []
for sample, s in spots.groupby("sample", sort=False):
    is_scc, is_stroma, is_muscle = (s["pathology"] == "SCC"), s["pathology"].isin(STROMA), (s["pathology"] == "Muscle")
    row = {
        "sample": sample,
        "malignant_in_SCC": s.loc[is_scc, "Malignant"].mean(),
        "malignant_in_stroma": s.loc[is_stroma, "Malignant"].mean(),
        "auroc_malignant_SCC": auroc(s["Malignant"], is_scc),
        "auroc_fibroblast_stroma": auroc(s["Fibroblast"], is_stroma),
        "auroc_myocyte_muscle": auroc(s["myocyte"], is_muscle),
    }
    if extra:
        row["malignant_in_SCC_alt"] = s.loc[is_scc, "Malignant_alt"].mean()
        row["malignant_in_stroma_alt"] = s.loc[is_stroma, "Malignant_alt"].mean()
    rows.append(row)
agreement = pd.DataFrame(rows)
agreement.round(3).to_csv(OUT / "agreement_by_sample.csv", index=False)

# ---- figure: grouped composition per pathology label (>= 50 spots) and per region ----
labels = by_path.index[by_path["n_spots"] >= 50]
labels = spots.loc[spots["pathology"].isin(labels)].groupby("pathology")["group:Malignant"].mean().sort_values().index
group_cols = [f"group:{g}" for g in GROUPS]
panels = [
    ("Pathology label", spots.groupby("pathology")[group_cols].mean().loc[labels], spots["pathology"].value_counts()),
    ("Region", spots.groupby("region")[group_cols].mean().loc[["nc", "transitory", "edge", "core"]],
     spots["region"].value_counts()),
]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [len(labels), 4]})
for ax, (title, table, counts) in zip(axes, panels):
    left = np.zeros(len(table))
    for col, color, name in zip(group_cols, GROUP_COLORS, GROUPS):
        ax.barh(range(len(table)), table[col], left=left, height=0.7, color=color,
                edgecolor="white", linewidth=1, label=name)
        left += table[col].to_numpy()
    ax.set_yticks(range(len(table)), [f"{i} (n={counts[i]})" for i in table.index])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean CARD proportion")
    ax.set_title(title, fontsize=9)
    ax.spines[["left", "bottom"]].set_visible(False)
axes[0].legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False)
fig.tight_layout()
fig.savefig(OUT / "card_composition.png")
plt.close(fig)

# ---- console summary ----
pd.set_option("display.width", 160)
show = ["n_spots", "Malignant", "Fibroblast", "T cell", "B cell", "Macrophage", "myocyte"] + extra
print("Mean proportion by pathology label (>= 50 spots):")
print(by_path.loc[by_path["n_spots"] >= 50, show].sort_values("n_spots", ascending=False).round(2).to_string())
print("\nMean proportion by region:")
print(by_region[show].round(2).to_string())
print("\nPer sample:")
print(agreement.round(2).to_string(index=False))
print(f"\nSaved {OUT}")
