"""Why is patient P7 the hardest held-out patient for every model?

For every labelled spot, a score for each class: the mean z-score (over all
labelled spots) of that class's 20 strongest logistic-regression genes from
09_feature_importance.py. Compares P7's scores with the other nine patients',
and checks spot quality (genes detected per spot).

Run from the project folder, after 09_feature_importance.py:
    python python/11_patient7.py
Output in results/patient7/:
    scores_by_patient_class.csv   mean and median of each score, per patient and class
    spot_quality.csv              median genes detected and SCT total per spot, per patient
    summary.csv                   P7 against the other patients, the numbers quoted in the report
    p7_signatures.png             core score of core spots and transitory score of transitory spots
"""

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from oscc import CLASSES, DATASET_PATH, RESULTS_DIR

OUT = RESULTS_DIR / "patient7"
OUT.mkdir(parents=True, exist_ok=True)
N_GENES = 20
PATIENTS = [f"P{i}" for i in range(1, 11)]
COLORS = {"core": "#2a78d6", "edge": "#eb6834", "transitory": "#1baf7a"}
INK, BODY, MUTED, GRID = "#16202C", "#4A5563", "#646B76", "#D9D7CF"

genes = {c: pd.read_csv(RESULTS_DIR / "feature_importance" / f"genes_{c}.csv").gene.head(N_GENES).tolist()
         for c in CLASSES}
all_genes = sorted(set(sum(genes.values(), [])))

# Read the labelled spots in chunks, so the whole matrix is never in memory.
adata = ad.read_h5ad(DATASET_PATH, backed="r")
obs = adata.obs.astype({"patient": str, "region": str})
rows = np.where((obs.region != "nc").values)[0]
cols = [adata.var_names.get_loc(g) for g in all_genes]
expr, detected, total = [], [], []
for start in range(0, len(rows), 2000):
    chunk = adata.X[rows[start:start + 2000]]
    chunk = chunk.tocsr() if sp.issparse(chunk) else sp.csr_matrix(chunk)
    detected.append(np.diff(chunk.indptr))
    total.append(np.asarray(np.expm1(chunk).sum(axis=1)).ravel())
    expr.append(chunk[:, cols].toarray())
spots = obs.iloc[rows][["patient", "region"]].copy()
expr = pd.DataFrame(np.vstack(expr), index=spots.index, columns=all_genes)
spots["genes_detected"] = np.concatenate(detected)
spots["sct_total"] = np.concatenate(total)

z = (expr - expr.mean()) / expr.std()
for c in CLASSES:
    spots[f"{c}_score"] = z[genes[c]].mean(axis=1)
score_cols = [f"{c}_score" for c in CLASSES]

table = spots.groupby(["patient", "region"])[score_cols].agg(["mean", "median"]).round(3)
table.to_csv(OUT / "scores_by_patient_class.csv")
quality = spots.groupby("patient")[["genes_detected", "sct_total"]].median().loc[PATIENTS]
quality.to_csv(OUT / "spot_quality.csv")


def median(score, patient_is_p7, region):
    sel = (spots.patient == "P7") == patient_is_p7
    return spots.loc[sel & (spots.region == region), score].median()


summary = pd.DataFrame([
    ("core score, P7 core spots", median("core_score", True, "core")),
    ("core score, other patients' core spots", median("core_score", False, "core")),
    ("core score, other patients' transitory spots", median("core_score", False, "transitory")),
    ("transitory score, P7 transitory spots", median("transitory_score", True, "transitory")),
    ("transitory score, other patients' transitory spots", median("transitory_score", False, "transitory")),
    ("transitory score, other patients' edge spots", median("transitory_score", False, "edge")),
    ("genes detected per spot, P7", quality.loc["P7", "genes_detected"]),
    ("genes detected per spot, lowest other patient", quality.drop("P7").genes_detected.min()),
    ("genes detected per spot, highest other patient", quality.drop("P7").genes_detected.max()),
    ("share of core spots, P7 (%)", 100 * (spots[spots.patient == "P7"].region == "core").mean()),
], columns=["quantity", "value"]).round(3)
summary.to_csv(OUT / "summary.csv", index=False)
print(summary.to_string(index=False))

# ---- figure: each patient's median (dot) and interquartile range (line) ----
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": BODY,
                     "xtick.color": BODY, "ytick.color": BODY, "savefig.dpi": 200})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
panels = [("core", "core_score", "transitory", "Core-gene score of core spots"),
          ("transitory", "transitory_score", "edge", "Transitory-gene score of transitory spots")]
for ax, (region, score, ref_region, title) in zip(axes, panels):
    for i, p in enumerate(PATIENTS):
        v = spots.loc[(spots.patient == p) & (spots.region == region), score]
        q1, q2, q3 = v.quantile([0.25, 0.5, 0.75])
        is_p7 = p == "P7"
        ax.plot([i, i], [q1, q3], color=COLORS[region], lw=2.5 if is_p7 else 1.5, alpha=1 if is_p7 else 0.6)
        ax.scatter([i], [q2], s=70 if is_p7 else 40, color=COLORS[region], zorder=3,
                   edgecolors=INK if is_p7 else "white", linewidths=1.5)
    ref = median(score, False, ref_region)
    ax.axhline(ref, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.text(9.4, ref, f"other patients'\n{ref_region} spots", color=MUTED, fontsize=9, va="center", ha="left")
    ax.set_xticks(range(10), PATIENTS)
    ax.get_xticklabels()[6].set_fontweight("bold")
    ax.set_xlim(-0.5, 9.4)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_ylabel("Score (mean z-score of 20 genes)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.supxlabel("Patient (dot = median spot, line = interquartile range)", fontsize=10, color=BODY)
fig.tight_layout(w_pad=6)
fig.savefig(OUT / "p7_signatures.png", bbox_inches="tight")
print(f"Saved {OUT}")
