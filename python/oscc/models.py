"""Classifier pipelines and their tuning grids.

Every step that learns something from data (gene selection, scaling, the
classifier) lives inside one scikit-learn Pipeline. Cross-validation refits the
whole pipeline on each training split, so the held-out patient never influences
which genes are kept or how features are scaled.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.utils.sparsefuncs import mean_variance_axis


class TopVarianceGenes(BaseEstimator, TransformerMixin):
    """Keep the n_genes most variable genes, chosen on the training data only.

    gene_cols    columns holding a gene's own-spot expression (ranked by variance)
    linked_cols  matching neighbour-mean columns; kept whenever their gene is kept
    Every other column (e.g. cell-type proportions) is always kept.
    Output is a dense array, since the selected matrix is small.
    """

    def __init__(self, n_genes=2000, gene_cols=None, linked_cols=None):
        self.n_genes = n_genes
        self.gene_cols = gene_cols
        self.linked_cols = linked_cols

    def fit(self, X, y=None):
        gene_cols = np.asarray([] if self.gene_cols is None else self.gene_cols, dtype=int)
        linked_cols = np.asarray([] if self.linked_cols is None else self.linked_cols, dtype=int)
        other_cols = np.setdiff1d(np.arange(X.shape[1]), np.concatenate([gene_cols, linked_cols]))

        chosen = np.array([], dtype=int)
        if len(gene_cols):
            _, variance = mean_variance_axis(sp.csr_matrix(X[:, gene_cols]), axis=0)
            chosen = np.argsort(variance)[::-1][: self.n_genes]
        kept = [other_cols, gene_cols[chosen]]
        if len(linked_cols):
            kept.append(linked_cols[chosen])
        self.columns_ = np.sort(np.concatenate(kept))
        return self

    def transform(self, X):
        X = X[:, self.columns_]
        return X.toarray() if sp.issparse(X) else np.asarray(X)


# name -> (classifier, grid of hyperparameters to tune).
# class_weight="balanced" up-weights the rarer classes (core is the smallest).
MODELS = {
    "logreg": (
        LogisticRegression(class_weight="balanced", max_iter=1000),
        {"clf__C": [0.001, 0.01, 0.1]},
    ),
    "svm_linear": (
        LinearSVC(class_weight="balanced"),
        {"clf__C": [0.0001, 0.001, 0.01]},
    ),
    "svm_rbf": (
        SVC(kernel="rbf", class_weight="balanced"),
        {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale"]},
    ),
    "rf": (
        RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=0),
        {"clf__min_samples_leaf": [1, 5, 20]},
    ),
}


def make_pipeline(model, n_genes, gene_cols, linked_cols):
    """Gene selection -> standardisation -> classifier, plus its tuning grid."""
    classifier, grid = MODELS[model]
    pipeline = Pipeline([
        ("select", TopVarianceGenes(n_genes, gene_cols, linked_cols)),
        ("scale", StandardScaler()),
        ("clf", classifier),
    ])
    return pipeline, grid
