"""Read the files exported by the R scripts and combine them into one AnnData.

Layout of the combined object (one row per spot, all ten samples, "nc" included):
    X                 log1p(SCT counts), sparse, spots x shared genes
    obs               sample, patient, region, pathology, array_row, array_col
    obsm["spatial"]   pixel coordinates (x, y)
    obsm["card"]      CARD cell-type proportions (only if R/02_run_card.R was run)
    obsp["neighbors"] row-normalised adjacency between touching spots of a sample
"""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from sklearn.neighbors import radius_neighbors_graph

from . import PROCESSED_DIR, PROJECT_DIR


def read_sample(sample_dir):
    """Load one sample folder. Returns (counts spots x genes, genes, meta)."""
    counts = scipy.io.mmread(sample_dir / "counts.mtx").T.tocsr().astype(np.float32)
    genes = pd.read_csv(sample_dir / "genes.tsv", header=None)[0].to_numpy()
    meta = pd.read_csv(sample_dir / "meta.csv")
    barcodes = pd.read_csv(sample_dir / "barcodes.tsv", header=None)[0].to_numpy()
    assert (meta["barcode"].to_numpy() == barcodes).all(), "meta.csv is out of order"

    card_file = sample_dir / "card_proportions.csv"
    card = pd.read_csv(card_file, index_col="barcode") if card_file.exists() else None
    return counts, genes, meta, card


def spot_neighbors(array_row, array_col):
    """Row-normalised adjacency of a Visium hexagonal grid.

    On the Visium array, the six spots touching a spot sit at (row, col +/- 2)
    and (row +/- 1, col +/- 1). Stretching rows by sqrt(3) puts all six at
    distance 2, so a radius just above 2 picks exactly the touching spots.
    Multiplying this matrix by a feature matrix gives each spot the mean of its
    neighbours' features. A spot with no neighbours, or with no recorded
    position (half of sample_3), is its own neighbour, so its "neighbour mean"
    is just its own value.
    """
    array_row, array_col = np.asarray(array_row, float), np.asarray(array_col, float)
    located = np.flatnonzero(~np.isnan(array_row))
    grid = np.column_stack([array_col[located], array_row[located] * np.sqrt(3)])
    touching = radius_neighbors_graph(grid, radius=2.1, include_self=False).tocoo()

    n = len(array_row)
    adjacency = sp.csr_matrix(
        (touching.data, (located[touching.row], located[touching.col])), shape=(n, n)
    )
    n_neighbors = np.asarray(adjacency.sum(axis=1)).ravel()
    alone = n_neighbors == 0
    adjacency = adjacency + sp.diags(alone.astype(float))
    return sp.diags(1.0 / np.where(alone, 1.0, n_neighbors)) @ adjacency


def build_dataset():
    """Combine every exported sample into a single AnnData object."""
    patients = pd.read_csv(PROJECT_DIR / "data" / "patient_info.csv").set_index("sample")
    sample_dirs = sorted(
        (d for d in PROCESSED_DIR.iterdir() if (d / "counts.mtx").exists()),
        key=lambda d: int(d.name.split("_")[1]),
    )
    if not sample_dirs:
        raise FileNotFoundError("No exported samples found. Run R/01_export_visium.R first.")

    samples = [read_sample(d) for d in sample_dirs]

    # Each sample kept a slightly different gene set, so use the genes all share.
    shared = set(samples[0][1])
    for _, genes, _, _ in samples[1:]:
        shared &= set(genes)
    shared = np.array(sorted(shared))

    has_card = all(card is not None for *_, card in samples)
    blocks, metas, cards, neighbor_blocks = [], [], [], []
    for counts, genes, meta, card in samples:
        column_of = pd.Series(np.arange(len(genes)), index=genes)
        blocks.append(counts[:, column_of[shared].to_numpy()])
        metas.append(meta)
        neighbor_blocks.append(spot_neighbors(meta["array_row"], meta["array_col"]))
        if has_card:
            # CARD drops a few low-count spots; those rows become NaN.
            cards.append(card.reindex(meta["barcode"]).to_numpy())
            card_columns = list(card.columns)

    obs = pd.concat(metas, ignore_index=True)
    obs["patient"] = obs["sample"].map(patients["patient"])
    obs.index = obs["sample"] + "_" + obs["barcode"]
    obs["pathology"] = obs["pathology"].fillna("Unlabelled")

    adata = ad.AnnData(
        X=sp.vstack(blocks).tocsr().log1p(),
        obs=obs[["sample", "patient", "region", "pathology", "array_row", "array_col", "x", "y"]],
        var=pd.DataFrame(index=shared),
    )
    adata.obsm["spatial"] = obs[["x", "y"]].to_numpy()
    adata.obsp["neighbors"] = sp.block_diag(neighbor_blocks).tocsr()
    if has_card:
        adata.obsm["card"] = pd.DataFrame(np.vstack(cards), index=adata.obs_names, columns=card_columns)
    return adata
