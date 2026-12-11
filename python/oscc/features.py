"""Turn the combined AnnData into a feature matrix for the classifier."""

import numpy as np
import scipy.sparse as sp

from . import CLASSES


KINDS = ["expr", "card", "stdecon", "expr_card", "expr_stdecon"]
ALIASES = {"props": "card", "both": "expr_card"}
DECONVOLUTION = {"card": "card", "stdecon": "stdecon", "expr_card": "card", "expr_stdecon": "stdecon"}


def make_features(adata, kind="expr", spatial=False):
    """Build features for the core / edge / transitory spots.

    kind     "expr"          gene expression (log1p SCT counts)
             "card"          CARD cell-type proportions (obsm["card"])
             "stdecon"       STdeconvolve cell-type group proportions (obsm["stdecon"])
             "expr_card"     gene expression and CARD side by side
             "expr_stdecon"  gene expression and STdeconvolve side by side
             ("props" and "both" are older names for "card" and "expr_card".)
    spatial  also append the mean of each feature over the touching spots.
             This uses neighbours' features only, never their labels, and only
             neighbours from the same tissue section, so nothing leaks between
             patients.

    Returns (X, y, groups, names, gene_cols, linked_cols, obs)
        X            sparse matrix, labelled spots x features
        y            region label per spot
        groups       patient per spot (for patient-wise cross-validation)
        names        feature names
        gene_cols    column indices holding a gene's own-spot expression
        linked_cols  column indices of the matching neighbour-mean columns
                     (empty unless spatial expression features are used)
        obs          metadata of the kept spots
    """
    neighbors = adata.obsp["neighbors"]
    blocks, names = [], []
    gene_cols = np.array([], dtype=int)
    linked_cols = np.array([], dtype=int)
    keep = adata.obs["region"].isin(CLASSES).to_numpy()

    def add(block, block_names):
        start = sum(b.shape[1] for b in blocks)
        blocks.append(sp.csr_matrix(block))
        names.extend(block_names)
        return np.arange(start, start + block.shape[1])

    kind = ALIASES.get(kind, kind)
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    decon = DECONVOLUTION.get(kind)
    if decon:
        if decon not in adata.obsm:
            raise ValueError(f'No obsm["{decon}"] in the dataset. Run python/08_add_deconvolution.py.')
        props = adata.obsm[decon]
        keep = keep & props.notna().all(axis=1).to_numpy()  # spots the method did not deconvolve
        values = props.fillna(0).to_numpy()
        add(values, [f"{decon}:{c}" for c in props.columns])
        if spatial:
            add(neighbors @ values, [f"{decon}:{c}|nbr" for c in props.columns])

    if kind.startswith("expr"):
        gene_cols = add(adata.X, list(adata.var_names))
        if spatial:
            linked_cols = add(neighbors @ adata.X, [f"{g}|nbr" for g in adata.var_names])

    X = sp.hstack(blocks).tocsr()[keep]
    obs = adata.obs[keep]
    return (X, obs["region"].to_numpy(), obs["patient"].to_numpy(),
            np.array(names), gene_cols, linked_cols, obs)
