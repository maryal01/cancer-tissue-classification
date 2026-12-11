"""Step 4 (Python): train and evaluate a classifier with leave-one-patient-out CV.

Run from the project folder, for example:
    python python/02_train_eval.py --features expr --model logreg
    python python/02_train_eval.py --features expr_card --model svm_rbf
    python python/02_train_eval.py --features expr_stdecon --model rf
    python python/02_train_eval.py --features card --model logreg --spatial

--features  expr          gene expression only
            card          CARD proportions only (9 cell types)
            stdecon       STdeconvolve proportions only (12 named groups)
            expr_card     gene expression + CARD
            expr_stdecon  gene expression + STdeconvolve

Evaluation design
    Outer loop  hold out one patient, train on the other nine, predict the held-out one.
    Inner loop  on the nine training patients only, pick hyperparameters with
                patient-grouped 3-fold CV (macro-F1).
    Gene selection and scaling are refit inside every training split.

Outputs in results/<run name>/
    predictions.csv  one row per spot: true label, predicted label, coordinates
    metrics.csv      one row per held-out patient
"""

import argparse
import time

import anndata as ad
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from oscc import CLASSES, DATASET_PATH, RESULTS_DIR
from oscc.features import ALIASES, KINDS, make_features
from oscc.models import MODELS, make_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--features", choices=KINDS + list(ALIASES), default="expr")
parser.add_argument("--model", choices=list(MODELS), default="logreg")
parser.add_argument("--spatial", action="store_true", help="add neighbour-mean features")
parser.add_argument("--n-genes", type=int, default=2000, help="most variable genes kept per fold")
parser.add_argument("--n-jobs", type=int, default=-1,
                    help="parallel tuning jobs (-1 = all cores; lower it if memory runs short)")
args = parser.parse_args()
args.features = ALIASES.get(args.features, args.features)

run_name = f"{args.features}{'_spatial' if args.spatial else ''}_{args.model}"
out_dir = RESULTS_DIR / run_name
out_dir.mkdir(parents=True, exist_ok=True)

adata = ad.read_h5ad(DATASET_PATH)
X, y, groups, names, gene_cols, linked_cols, obs = make_features(adata, args.features, args.spatial)
pipeline, grid = make_pipeline(args.model, args.n_genes, gene_cols, linked_cols)
print(f"{run_name}: {X.shape[0]} spots, {X.shape[1]} candidate features, "
      f"{len(set(groups))} patients")

predictions, metrics = [], []
for train, test in LeaveOneGroupOut().split(X, y, groups):
    start = time.time()
    held_out = groups[test][0]

    search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=GroupKFold(n_splits=3), n_jobs=args.n_jobs)
    search.fit(X[train], y[train], groups=groups[train])

    predicted = search.predict(X[test])
    fold = obs.iloc[test][["sample", "patient", "x", "y"]].copy()
    fold["true"], fold["predicted"] = y[test], predicted
    predictions.append(fold)

    row = {
        "patient": held_out,
        "n_spots": len(test),
        "macro_f1": f1_score(y[test], predicted, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y[test], predicted),
        # A large gap between training and held-out scores signals overfitting.
        "train_macro_f1": f1_score(y[train], search.predict(X[train]), average="macro"),
        "best_params": str(search.best_params_),
    }
    per_class = f1_score(y[test], predicted, average=None, labels=CLASSES)
    row.update({f"f1_{c}": score for c, score in zip(CLASSES, per_class)})
    metrics.append(row)
    print(f"  held out {held_out:>3}: macro-F1 {row['macro_f1']:.3f}  "
          f"(train {row['train_macro_f1']:.3f})  {time.time() - start:.0f}s")

predictions = pd.concat(predictions)
metrics = pd.DataFrame(metrics)
predictions.to_csv(out_dir / "predictions.csv", index_label="spot")
metrics.to_csv(out_dir / "metrics.csv", index=False)

print(f"\nMean over held-out patients: macro-F1 {metrics['macro_f1'].mean():.3f} "
      f"+/- {metrics['macro_f1'].std():.3f}, "
      f"balanced accuracy {metrics['balanced_accuracy'].mean():.3f}")
print(f"Saved {out_dir}")
