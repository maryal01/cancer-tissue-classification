"""Step 6 (Python): graph neural network with leave-one-patient-out evaluation.

Run from the project folder (needs PyTorch: pip install torch), for example:
    python python/05_train_gnn.py                    # gene expression only
    python python/05_train_gnn.py --features expr_card     # gene expression + CARD proportions
    python python/05_train_gnn.py --features expr_stdecon  # gene expression + STdeconvolve groups
    python python/05_train_gnn.py --no-graph         # same network without the graph (MLP)

The network is described in python/oscc/gnn.py: each spot is a node, touching
spots are joined by an edge, and two GraphSAGE layers let each spot use its
neighbours' expression.

Evaluation design (as in 02_train_eval.py)
    Outer loop  hold out one patient, train on the other nine, predict the held-out one.
    Inner loop  on the nine training patients only, choose the number of
                training epochs with patient-grouped 3-fold CV (macro-F1).
    Gene selection and scaling are refit inside every training split.
    The other network settings are fixed in advance (GNNSettings in gnn.py).

Outputs in results/<features>_gnn/ (or <features>_mlp/ with --no-graph), in the
same format as 02_train_eval.py, so python/03_figures.py works on them:
    predictions.csv  one row per spot: true label, predicted label, coordinates
    metrics.csv      one row per held-out patient
"""

import argparse
import os
import time

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from oscc import CLASSES, DATASET_PATH, RESULTS_DIR
from oscc.gnn import GNNSettings, macro_f1, make_graph, node_features, predict, spot_labels, train

parser = argparse.ArgumentParser()
parser.add_argument("--features", choices=["expr", "expr_card", "expr_stdecon", "both"], default="expr",
                    help="expr = gene expression; expr_card / expr_stdecon = gene expression + "
                         "CARD / STdeconvolve proportions (both = expr_card)")
parser.add_argument("--no-graph", action="store_true", help="drop the neighbour term (MLP)")
parser.add_argument("--layer", choices=["sage", "gat"], default="sage",
                    help="sage = GraphSAGE (mean of the touching spots); gat = graph attention")
parser.add_argument("--n-genes", type=int, default=2000, help="most variable genes kept per fold")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.set_num_threads(os.cpu_count())  # PyTorch's default leaves some cores idle
settings = GNNSettings(graph=not args.no_graph, layer=args.layer)
args.features = {"both": "expr_card"}.get(args.features, args.features)
decon = {"expr_card": "card", "expr_stdecon": "stdecon"}.get(args.features)
run_name = f"{args.features}_{('gat' if settings.layer == 'gat' else 'gnn') if settings.graph else 'mlp'}"
out_dir = RESULTS_DIR / run_name
out_dir.mkdir(parents=True, exist_ok=True)

adata = ad.read_h5ad(DATASET_PATH)
if decon and decon not in adata.obsm:
    raise ValueError(f'No obsm["{decon}"] in the dataset. Run python/08_add_deconvolution.py.')
adjacency = adata.obsp["neighbors"]
patient = adata.obs["patient"].to_numpy()
y = spot_labels(adata, decon)
patients = sorted(np.unique(patient), key=lambda p: int(p.lstrip("P")))
print(f"{run_name}: {(y >= 0).sum()} spots to classify, {adata.n_obs} nodes, "
      f"{len(patients)} patients\n{settings}")


def labelled_spots_of(group):
    return np.flatnonzero(np.isin(patient, group) & (y >= 0))


def sections_of(group):
    """Every spot (nc included) of these patients' tissue sections."""
    return np.flatnonzero(np.isin(patient, group))


def choose_epochs(train_patients):
    """Number of epochs with the best mean validation macro-F1 over
    patient-grouped 3-fold CV on the training patients."""
    spots = labelled_spots_of(train_patients)
    curves = []
    for inner_train, inner_val in GroupKFold(n_splits=3).split(spots, groups=patient[spots]):
        fit_on = spots[inner_train]
        x = node_features(adata, fit_on, args.n_genes, decon)
        train_graph = make_graph(x, adjacency, y, sections_of(np.unique(patient[fit_on])))
        val_graph = make_graph(x, adjacency, y, sections_of(np.unique(patient[spots[inner_val]])))
        _, scores = train(train_graph, settings, settings.max_epochs, args.seed, val_graph)
        curves.append(pd.Series(scores))
    mean_curve = pd.concat(curves, axis=1).mean(axis=1)
    return int(mean_curve.idxmax()), mean_curve.max()


predictions, metrics = [], []
for held_out in patients:
    start = time.time()
    train_patients = [p for p in patients if p != held_out]
    n_epochs, inner_f1 = choose_epochs(train_patients)

    # Refit on all nine training patients for the chosen number of epochs.
    x = node_features(adata, labelled_spots_of(train_patients), args.n_genes, decon)
    train_graph = make_graph(x, adjacency, y, sections_of(train_patients))
    test_graph = make_graph(x, adjacency, y, sections_of([held_out]))
    model, _ = train(train_graph, settings, n_epochs, args.seed)

    scored = test_graph.labelled.numpy()
    true = np.array(CLASSES)[test_graph.y.numpy()[scored]]
    predicted = np.array(CLASSES)[predict(model, test_graph)[scored]]
    fold = adata.obs.iloc[test_graph.nodes[scored]][["sample", "patient", "x", "y"]].copy()
    fold["true"], fold["predicted"] = true, predicted
    predictions.append(fold)

    row = {
        "patient": held_out,
        "n_spots": int(scored.sum()),
        "macro_f1": f1_score(true, predicted, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(true, predicted),
        # A large gap between training and held-out scores signals overfitting.
        "train_macro_f1": macro_f1(model, train_graph),
        "best_params": str({"epochs": n_epochs}),
    }
    per_class = f1_score(true, predicted, average=None, labels=CLASSES)
    row.update({f"f1_{c}": score for c, score in zip(CLASSES, per_class)})
    metrics.append(row)
    print(f"  held out {held_out:>3}: macro-F1 {row['macro_f1']:.3f}  "
          f"(train {row['train_macro_f1']:.3f}, inner CV {inner_f1:.3f}, "
          f"{n_epochs} epochs)  {time.time() - start:.0f}s")

predictions = pd.concat(predictions)
metrics = pd.DataFrame(metrics)
predictions.to_csv(out_dir / "predictions.csv", index_label="spot")
metrics.to_csv(out_dir / "metrics.csv", index=False)

print(f"\nMean over held-out patients: macro-F1 {metrics['macro_f1'].mean():.3f} "
      f"+/- {metrics['macro_f1'].std():.3f}, "
      f"balanced accuracy {metrics['balanced_accuracy'].mean():.3f}")
print(f"Saved {out_dir}")
