"""Compare STdeconvolve and CARD with the pathologist's labels.

Run from the project folder after R/01_card_all_samples.R and R/03_stdeconvolve.R:
    python python/07_compare_deconvolution.py

STdeconvolve topics are turned into cell-type groups with results/stdeconvolve/topic_labels.csv.
A topic named as a mixture of k groups gives 1/k of its proportion to each group.

Writes
    results/stdeconvolve/group_proportions.csv   per spot: the 12 STdeconvolve groups (sum to 1)
    results/deconvolution_comparison/
        mean_by_pathology.csv     mean share of each shared category per pathology label, both methods
        auroc_by_sample.csv       per sample: how well each category picks out its own tissue
        auroc_summary.csv         the same, pooled over spots and as a mean over samples
        spot_correlation.csv      per-spot Pearson correlation between the two methods
        unmatched_topics_effect.csv  epithelial share in SCC with and without the 17 topics that
                                  have no Homework 4 marker
        auroc.png, mean_by_pathology.png, maps_<sample>.png
"""

import sys

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from oscc import DATASET_PATH, RESULTS_DIR

CARD_DIR, ST_DIR = RESULTS_DIR / "card", RESULTS_DIR / "stdeconvolve"
OUT = RESULTS_DIR / "deconvolution_comparison"
OUT.mkdir(parents=True, exist_ok=True)

EPITHELIAL = ["Activated basal", "Differentiated", "Inflammatory", "Partial-EMT", "Normal mucosa"]
ST_GROUPS = EPITHELIAL + ["Fibroblast", "Endothelial", "Macrophage", "Plasma/B",
                          "Skeletal muscle", "Glandular", "Low quality"]
CARD_TYPES = ["Malignant", "Fibroblast", "Endothelial", "Macrophage", "B cell", "myocyte",
              "T cell", "Dendritic", "Mast"]
# category shared by both methods: (STdeconvolve groups, CARD type)
SHARED = {
    "Epithelial": (EPITHELIAL, "Malignant"),
    "Fibroblast": (["Fibroblast"], "Fibroblast"),
    "Endothelial": (["Endothelial"], "Endothelial"),
    "Macrophage": (["Macrophage"], "Macrophage"),
    "Plasma/B": (["Plasma/B"], "B cell"),
    "Muscle": (["Skeletal muscle"], "myocyte"),
}
STROMA = ["Lymphocyte Negative Stroma", "Lymphocyte Positive Stroma"]
MUSCLE = ["Muscle", "Lymphocyte Positive Muscles"]
NON_EPITHELIAL = STROMA + MUSCLE + ["Glandular Stroma"]
POOR = ["Artifact", "Cautery", "Fold", "Edge Effects"]
# category -> (spots that should score high, spots that should score low; None = every other label)
TESTS = {
    "Epithelial": (["SCC"], NON_EPITHELIAL),
    "Fibroblast": (STROMA, ["SCC"]),
    "Muscle": (MUSCLE, None),
    "Plasma/B": (["Lymphocyte Positive Stroma"], ["Lymphocyte Negative Stroma"]),
    "Glandular": (["Glandular Stroma"], None),
    "Low quality": (POOR, None),
}
METHODS = {"CARD": "#6a4ce2", "STdeconvolve": "#ee7fac"}  # validated pair
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"
plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def topic_weights(labels, drop_unmatched=False):
    """Topic x group matrix: a mixture of k groups gives 1/k to each."""
    rows = {}
    for _, r in labels.iterrows():
        w = pd.Series(0.0, index=ST_GROUPS)
        if not (drop_unmatched and r["evidence"].startswith("No Table 1 marker")):
            groups = r["groups"].split(";")
            w[groups] = 1.0 / len(groups)
        rows[(r["sample"], r["topic"])] = w
    return pd.DataFrame(rows).T


def stdeconvolve_groups(drop_unmatched=False):
    labels = pd.read_csv(ST_DIR / "topic_labels.csv")
    weights = topic_weights(labels, drop_unmatched)
    frames = []
    for sample in labels["sample"].unique():
        theta = pd.read_csv(ST_DIR / f"{sample}_theta.csv", index_col="barcode")
        topics = [c for c in theta.columns if c.startswith("topic_")]
        w = weights.loc[sample].loc[topics]
        groups = theta[topics] @ w
        groups.index = sample + "_" + groups.index
        frames.append(groups)
    return pd.concat(frames)


def read_card():
    frames = []
    for f in sorted(CARD_DIR.glob("sample_*_CARD_proportions.csv")):
        card = pd.read_csv(f, index_col="barcode")
        card.index = card["sample"] + "_" + card.index
        frames.append(card[CARD_TYPES])
    return pd.concat(frames)


def auroc(score, positive, negative):
    keep = positive | negative
    n_pos, n_neg = positive[keep].sum(), negative[keep].sum()
    if n_pos < 10 or n_neg < 10:
        return np.nan
    return roc_auc_score(positive[keep], score[keep])


def test_masks(pathology, category):
    pos_labels, neg_labels = TESTS[category]
    positive = pathology.isin(pos_labels)
    negative = pathology.isin(neg_labels) if neg_labels else ~positive
    return positive.to_numpy(), negative.to_numpy()


# ---------------------------------------------------------------- data
obs = ad.read_h5ad(DATASET_PATH, backed="r").obs[["sample", "patient", "pathology", "region", "x", "y"]].copy()
for col in ["sample", "patient", "pathology", "region"]:
    obs[col] = obs[col].astype(str)
st = stdeconvolve_groups()
st_hw4_only = stdeconvolve_groups(drop_unmatched=True)
card = read_card()

st_out = pd.concat([obs.loc[st.index, ["sample", "pathology", "region"]], st.round(6)], axis=1)
st_out.to_csv(ST_DIR / "group_proportions.csv", index_label="spot")

both = obs.index[obs.index.isin(card.index) & obs.index.isin(st.index)]
both = both[obs.loc[both, "pathology"] != "Unlabelled"]
obs = obs.loc[both]
print(f"{len(both)} labelled spots have both CARD and STdeconvolve "
      f"(sample_3: {(obs['sample'] == 'sample_3').sum()} of 953)")

scores = {}  # (method, category) -> per-spot score
for cat, (groups, card_type) in SHARED.items():
    scores[("STdeconvolve", cat)] = st.loc[both, groups].sum(axis=1)
    scores[("CARD", cat)] = card.loc[both, card_type]
for cat in ["Glandular", "Low quality"]:
    scores[("STdeconvolve", cat)] = st.loc[both, cat]
scores = pd.DataFrame(scores)
scores.columns = pd.MultiIndex.from_tuples(scores.columns, names=["method", "category"])

# ---------------------------------------------------------------- mean share per pathology label
order = obs["pathology"].value_counts().index
mean = scores.groupby(obs["pathology"]).mean().loc[order]
mean.insert(0, ("", "n_spots"), obs["pathology"].value_counts().loc[order])
mean.round(3).to_csv(OUT / "mean_by_pathology.csv")

# ---------------------------------------------------------------- AUROC per sample and pooled
rows = []
for sample, s in obs.groupby("sample", sort=False, observed=True):
    for cat in TESTS:
        pos, neg = test_masks(s["pathology"], cat)
        for method in METHODS:
            if (method, cat) in scores:
                rows.append({"sample": sample, "category": cat, "method": method,
                             "n_positive": int(pos.sum()), "n_negative": int(neg.sum()),
                             "auroc": auroc(scores.loc[s.index, (method, cat)].to_numpy(), pos, neg)})
by_sample = pd.DataFrame(rows)
by_sample.round(3).to_csv(OUT / "auroc_by_sample.csv", index=False)

rows = []
for cat in TESTS:
    pos, neg = test_masks(obs["pathology"], cat)
    for method in METHODS:
        if (method, cat) not in scores:
            continue
        per = by_sample.query("category == @cat and method == @method")["auroc"].dropna()
        rows.append({"category": cat, "method": method, "test": f"{'+'.join(TESTS[cat][0])} vs "
                     f"{'+'.join(TESTS[cat][1]) if TESTS[cat][1] else 'all other labels'}",
                     "pooled_auroc": auroc(scores[(method, cat)].to_numpy(), pos, neg),
                     "mean_auroc_over_samples": per.mean(), "sd": per.std(), "n_samples": len(per)})
summary = pd.DataFrame(rows)
summary.round(3).to_csv(OUT / "auroc_summary.csv", index=False)
print(summary.round(3).to_string(index=False))

# ---------------------------------------------------------------- per-spot agreement between methods
rows = []
for cat in SHARED:
    a, b = scores[("CARD", cat)], scores[("STdeconvolve", cat)]
    per = [np.corrcoef(a[idx], b[idx])[0, 1] for _, idx in obs.groupby("sample", observed=True).groups.items()]
    rows.append({"category": cat, "pearson_all_spots": np.corrcoef(a, b)[0, 1],
                 "median_pearson_per_sample": np.nanmedian(per),
                 "mean_CARD": a.mean(), "mean_STdeconvolve": b.mean()})
corr = pd.DataFrame(rows)
corr.round(3).to_csv(OUT / "spot_correlation.csv", index=False)
print(corr.round(3).to_string(index=False))

# ---------------------------------------------------------------- effect of naming the 17 topics
rows = []
for sample, s in obs.groupby("sample", sort=False, observed=True):
    pos, neg = test_masks(s["pathology"], "Epithelial")
    full = st.loc[s.index, EPITHELIAL].sum(axis=1)
    hw4 = st_hw4_only.loc[s.index, EPITHELIAL].sum(axis=1)
    unassigned = 1 - st_hw4_only.loc[s.index].sum(axis=1)
    rows.append({"sample": sample, "patient": s["patient"].iloc[0],
                 "epithelial_in_SCC_all_topics": full[pos].mean(),
                 "epithelial_in_SCC_table1_only": hw4[pos].mean(),
                 "unassigned_in_SCC_table1_only": unassigned[pos].mean(),
                 "malignant_in_SCC_CARD": scores.loc[s.index, ("CARD", "Epithelial")][pos].mean(),
                 "auroc_all_topics": auroc(full.to_numpy(), pos, neg),
                 "auroc_table1_only": auroc(hw4.to_numpy(), pos, neg)})
effect = pd.DataFrame(rows)
effect.round(3).to_csv(OUT / "unmatched_topics_effect.csv", index=False)
print(effect.round(3).to_string(index=False))

# ---------------------------------------------------------------- figure: AUROC per category
cats = [c for c in TESTS if c in SHARED]  # categories both methods estimate
fig, ax = plt.subplots(figsize=(5.2, 2.8))
offsets = {"CARD": -0.17, "STdeconvolve": 0.17}
for method, color in METHODS.items():
    for i, cat in enumerate(cats):
        vals = by_sample.query("category == @cat and method == @method")["auroc"].dropna()
        y = i + offsets[method]
        ax.scatter(vals, np.full(len(vals), y) + np.random.default_rng(i).uniform(-0.05, 0.05, len(vals)),
                   s=14, color=color, alpha=0.45, linewidths=0, zorder=2)
        ax.scatter([vals.mean()], [y], s=60, color=color, edgecolors="white", linewidths=1.5, zorder=3,
                   label=method if i == 0 else None)
        ax.text(1.005, y, f"{vals.mean():.2f}", va="center", fontsize=8, color=INK,
                transform=ax.get_yaxis_transform())
ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (2, 2)), zorder=1)
labels = {"Epithelial": "Epithelial / malignant\nSCC vs stroma, muscle, gland",
          "Fibroblast": "Fibroblast\nstroma vs SCC",
          "Muscle": "Muscle\nmuscle vs rest",
          "Plasma/B": "Plasma / B cell\nLP vs LN stroma"}
ax.set_yticks(range(len(cats)), [labels[c] for c in cats])
ax.invert_yaxis()
ax.set_xlim(0.3, 1.0)
ax.set_xlabel("AUROC against the pathology label (dot = one sample, large dot = mean)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.spines[["left", "bottom"]].set_visible(False)
ax.tick_params(length=0)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
fig.savefig(OUT / "auroc.png")
plt.close(fig)

# ---------------------------------------------------------------- figure: mean share per label
show = [l for l in order if (obs["pathology"] == l).sum() >= 150]
fig, axes = plt.subplots(1, len(SHARED), figsize=(10, 2.9), sharey=True, gridspec_kw={"wspace": 0.35})
for ax, cat in zip(axes, SHARED):
    for j, (method, color) in enumerate(METHODS.items()):
        vals = mean.loc[show, (method, cat)]
        ax.barh(np.arange(len(show)) + (j - 0.5) * 0.38, vals, height=0.36, color=color,
                label=method, edgecolor="white", linewidth=0.5)
    ax.set_title(cat, fontsize=9)
    top = 1.0 if cat == "Epithelial" else 0.4
    ax.set_xlim(0, top)
    ax.set_xticks([0, top / 2, top], ["0", f"{top / 2:g}", f"{top:g}"])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_yticks(range(len(show)), [f"{l} ({(obs['pathology'] == l).sum()})" for l in show])
axes[0].invert_yaxis()
axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=2, frameon=False)
fig.supxlabel("Mean estimated share", fontsize=9, y=-0.04)
fig.savefig(OUT / "mean_by_pathology.png")
plt.close(fig)

# ---------------------------------------------------------------- figure: tissue maps for one sample
PATH_COLORS = {"SCC": "#257de0", "Lymphocyte Negative Stroma": "#f2a600",
               "Lymphocyte Positive Stroma": "#f47230", "Muscle": "#ec4647",
               "Lymphocyte Positive Muscles": "#ec4647", "Glandular Stroma": "#00b894",
               "Keratin": "#6a4ce2", "Non-cancerous Mucosa": "#008a17"}
for sample in (sys.argv[1:] or ["sample_2", "sample_5"]):
    s = obs[obs["sample"] == sample]
    panels = [("Pathologist", None),
              ("CARD malignant", scores.loc[s.index, ("CARD", "Epithelial")]),
              ("STdeconvolve epithelial", scores.loc[s.index, ("STdeconvolve", "Epithelial")])]
    fig = plt.figure(figsize=(9, 3.6))
    axes = [fig.add_axes([0.01 + i * 0.33, 0.22, 0.31, 0.68]) for i in range(3)]
    for ax, (title, values) in zip(axes, panels):
        if values is None:
            colors = s["pathology"].map(PATH_COLORS).fillna("#c8c7c0")
            ax.scatter(s["x"], s["y"], c=colors.tolist(), s=4, linewidths=0)
            present = [l for l in PATH_COLORS if (s["pathology"] == l).any()]
            for l in present:
                ax.scatter([], [], c=PATH_COLORS[l], s=12, label=l.replace("Lymphocyte ", "Lymph. "))
            ax.scatter([], [], c="#c8c7c0", s=12, label="Other")
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2, frameon=False, fontsize=6.5,
                      handletextpad=0.2, columnspacing=0.8)
        else:
            sc = ax.scatter(s["x"], s["y"], c=values, cmap="Blues", vmin=0, vmax=1, s=4, linewidths=0)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    cbar = fig.colorbar(sc, cax=fig.add_axes([0.45, 0.13, 0.4, 0.03]), orientation="horizontal")
    cbar.set_label("Estimated share", fontsize=8)
    cbar.outline.set_visible(False)
    fig.suptitle(f"{sample} ({s['patient'].iloc[0]})", fontsize=10, y=1.02)
    fig.savefig(OUT / f"maps_{sample}.png")
    plt.close(fig)
print("wrote", OUT)
