"""Step 7 (Python): compare finished runs on the same held-out patients.

Run from the project folder, for example:
    python python/06_compare_models.py                        # every finished run listed in RUNS
    python python/06_compare_models.py expr_logreg expr_gnn   # any runs in results/
    python python/06_compare_models.py --all-spots            # each run on all of its own spots

Every run was evaluated leaving one patient out, so each spot's prediction was
made by a model that never saw its patient.

By default every run is scored on the spots that ALL the listed runs predicted.
CARD did not deconvolve half of sample_3 (spots without coordinates), so runs that
use CARD predict 172 fewer labelled spots; scoring everything on the shared spots
keeps the comparison fair. Training macro-F1 comes from each run's metrics.csv.

Outputs in results/
    model_comparison.csv              one row per run: per-patient summary and pooled metrics
    model_comparison_per_patient.csv  macro-F1 of every run on every held-out patient
"""

import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support

from oscc import CLASSES, RESULTS_DIR

RUNS = [f"{features}_{model}"
        for features in ["expr", "expr_card", "expr_stdecon", "card", "stdecon"]
        for model in ["logreg", "svm_rbf", "rf", "gnn"]]
# GNN variants on genes: the same network without neighbours (MLP) and with graph attention (GAT)
RUNS += ["expr_mlp", "expr_gat"]

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="*", help="folders in results/ (default: every finished run in RUNS)")
parser.add_argument("--all-spots", action="store_true", help="score each run on all of its own spots")
args = parser.parse_args()
runs = args.runs or [r for r in RUNS if (RESULTS_DIR / r / "predictions.csv").exists()]

predictions = {r: pd.read_csv(RESULTS_DIR / r / "predictions.csv", index_col="spot") for r in runs}
shared = None
for p in predictions.values():
    shared = p.index if shared is None else shared.intersection(p.index)
print(f"{len(runs)} runs; {len(shared)} spots predicted by all of them"
      + ("" if args.all_spots else " (used for every run)"))

rows, per_patient = [], {}
for run, p in predictions.items():
    if not args.all_spots:
        p = p.loc[shared]
    true, predicted = p["true"], p["predicted"]
    by_patient = pd.DataFrame({
        patient: {"macro_f1": f1_score(d["true"], d["predicted"], average="macro"),
                  "balanced_accuracy": balanced_accuracy_score(d["true"], d["predicted"])}
        for patient, d in p.groupby("patient")
    }).T
    metrics = pd.read_csv(RESULTS_DIR / run / "metrics.csv").set_index("patient")
    per_patient[run] = by_patient["macro_f1"]

    # Per held-out patient: patients are the independent units.
    row = {
        "run": run,
        "n_spots": len(p),
        "macro_f1_mean": by_patient["macro_f1"].mean(),
        "macro_f1_sd": by_patient["macro_f1"].std(),
        "macro_f1_median": by_patient["macro_f1"].median(),
        "macro_f1_worst": f"{by_patient['macro_f1'].min():.3f} ({by_patient['macro_f1'].idxmin()})",
        "balanced_accuracy_mean": by_patient["balanced_accuracy"].mean(),
        "train_macro_f1_mean": metrics["train_macro_f1"].mean(),
    }
    # Pooled over all held-out spots (the confusion matrix view).
    precision, recall, f1, _ = precision_recall_fscore_support(true, predicted, labels=CLASSES, zero_division=0)
    row.update({
        "pooled_macro_f1": f1_score(true, predicted, average="macro"),
        "pooled_balanced_accuracy": balanced_accuracy_score(true, predicted),
        "pooled_accuracy": accuracy_score(true, predicted),
    })
    for i, c in enumerate(CLASSES):
        row.update({f"precision_{c}": precision[i], f"recall_{c}": recall[i], f"f1_{c}": f1[i]})
    rows.append(row)

table = pd.DataFrame(rows)
per_patient = pd.DataFrame(per_patient)
per_patient = per_patient.loc[sorted(per_patient.index, key=lambda p: int(p.lstrip("P")))]
table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
per_patient.to_csv(RESULTS_DIR / "model_comparison_per_patient.csv", index_label="patient")

pd.set_option("display.width", 250)
print(table.set_index("run")[["n_spots", "macro_f1_mean", "macro_f1_sd", "macro_f1_worst",
                              "balanced_accuracy_mean", "train_macro_f1_mean", "pooled_macro_f1"]]
      .to_string(float_format=lambda v: f"{v:.3f}"))
print("\nMacro-F1 per held-out patient\n" + per_patient.to_string(float_format=lambda v: f"{v:.3f}"))
print(f"\nSaved {RESULTS_DIR / 'model_comparison.csv'} and model_comparison_per_patient.csv")
