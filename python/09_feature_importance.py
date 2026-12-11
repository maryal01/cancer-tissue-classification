"""Part 4: which features drive the predictions?

Run from the project folder after the logistic-regression runs of 02_train_eval.py:
    python python/09_feature_importance.py

For each held-out patient, the logistic-regression pipeline is refit on the other
nine patients exactly as in 02_train_eval.py (gene selection and scaling inside the
training patients, C as tuned there). Features are standardised, so coefficients
are comparable: a positive coefficient for a class raises that class's score.

Writes into results/feature_importance/
    genes_<class>.csv       every gene: mean coefficient over the 10 folds, SD, number of
                            folds it was among the 2000 kept genes, and how many folds
                            agree with the mean's sign
    proportions.csv         mean coefficient of each CARD type / STdeconvolve group per class
    top_genes.png, proportion_coefficients.png
"""

import ast

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from oscc import CLASSES, DATASET_PATH, RESULTS_DIR
from oscc.features import make_features
from oscc.models import make_pipeline

OUT = RESULTS_DIR / "feature_importance"
OUT.mkdir(parents=True, exist_ok=True)
CLASS_COLORS = {"core": "#2a78d6", "edge": "#eb6834", "transitory": "#1baf7a"}
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dd"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})

adata = ad.read_h5ad(DATASET_PATH)


def fold_coefficients(kind):
    """Coefficients (classes x features) of the model fit without each patient."""
    X, y, groups, names, gene_cols, linked_cols, _ = make_features(adata, kind)
    pipeline, grid = make_pipeline("logreg", 2000, gene_cols, linked_cols)
    stored = RESULTS_DIR / f"{kind}_logreg" / "metrics.csv"
    tuned = (pd.read_csv(stored).set_index("patient")["best_params"].map(ast.literal_eval)
             if stored.exists() else None)
    folds = {}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        held_out = groups[test][0]
        if tuned is not None:
            model = pipeline.set_params(**tuned[held_out]).fit(X[train], y[train])
        else:
            search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=GroupKFold(n_splits=3), n_jobs=-1)
            model = search.fit(X[train], y[train], groups=groups[train]).best_estimator_
        assert list(model["clf"].classes_) == CLASSES
        coef = pd.DataFrame(0.0, index=CLASSES, columns=names)
        coef.iloc[:, model["select"].columns_] = model["clf"].coef_
        folds[held_out] = coef
        print(f"  {kind}: fold without {held_out} done")
    return folds


# ---------------------------------------------------------------- genes
folds = fold_coefficients("expr")
top = {}
for c in CLASSES:
    per_fold = pd.DataFrame({p: f.loc[c] for p, f in folds.items()})  # genes x folds
    mean = per_fold.mean(axis=1)
    table = pd.DataFrame({
        "mean_coef": mean, "sd": per_fold.std(axis=1),
        "n_folds_kept": (per_fold != 0).sum(axis=1),
        "n_folds_same_sign": (np.sign(per_fold).to_numpy() == np.sign(mean).to_numpy()[:, None]).sum(axis=1),
    }).query("n_folds_kept > 0").sort_values("mean_coef", ascending=False)
    table.round(4).to_csv(OUT / f"genes_{c}.csv", index_label="gene")
    top[c] = table.head(10)
    print(f"\n{c}: top genes\n" + table.head(10).round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(9, 2.9))
for ax, c in zip(axes, CLASSES):
    t = top[c].iloc[::-1]
    ax.barh(range(len(t)), t["mean_coef"], xerr=t["sd"], color=CLASS_COLORS[c], height=0.65,
            error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capsize": 0})
    ax.set_yticks(range(len(t)), t.index, fontstyle="italic")
    ax.set_title(f"Raises {c}", fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
fig.supxlabel("Mean logistic-regression coefficient over the 10 folds (bar = SD)", fontsize=8.5, y=-0.02)
fig.tight_layout()
fig.savefig(OUT / "top_genes.png")
plt.close(fig)

# ---------------------------------------------------------------- deconvolution proportions
tables = {}
for kind in ["card", "stdecon"]:
    f = fold_coefficients(kind)
    mean = sum(f.values()) / len(f)
    mean.columns = [n.split(":", 1)[1] for n in mean.columns]
    tables[kind] = mean
pd.concat(tables, axis=1).T.round(3).to_csv(OUT / "proportions.csv", index_label=["method", "feature"])
print("\n" + pd.concat(tables, axis=1).T.round(2).to_string())

fig, axes = plt.subplots(2, 1, figsize=(6.6, 3.4), gridspec_kw={"height_ratios": [1, 1], "hspace": 0.9})
vmax = max(np.abs(t.to_numpy()).max() for t in tables.values())
for ax, (kind, title) in zip(axes, [("card", "CARD (9 reference cell types)"),
                                     ("stdecon", "STdeconvolve (12 named groups)")]):
    t = tables[kind]
    im = ax.imshow(t.to_numpy(), cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(3), CLASSES)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 * vmax else INK)
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
cbar = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
cbar.set_label("Mean coefficient (proportions only)", fontsize=8)
cbar.outline.set_visible(False)
fig.savefig(OUT / "proportion_coefficients.png")
plt.close(fig)
print(f"Saved {OUT}")
