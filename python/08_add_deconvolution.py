"""Add both deconvolutions to the combined dataset, so the classifiers can use them.

Run from the project folder after python/07_compare_deconvolution.py:
    python python/08_add_deconvolution.py

Sets, in data/processed/oscc.h5ad,
    obsm["card"]     CARD proportions of the 9 reference cell types, from
                     results/card/<sample>_CARD_proportions.csv (R/01_card_all_samples.R).
                     NaN for spots CARD did not deconvolve (half of sample_3).
    obsm["stdecon"]  STdeconvolve proportions of the 12 named cell-type groups, from
                     results/stdeconvolve/group_proportions.csv.

Topics cannot be used as features directly: each sample has its own topics, so
"topic_3" means something different in every patient. Naming the topics
(results/stdeconvolve/topic_labels.csv) puts all ten samples on the same 12 groups.
"""

import anndata as ad
import numpy as np
import pandas as pd

from oscc import DATASET_PATH, RESULTS_DIR

adata = ad.read_h5ad(DATASET_PATH)

card = pd.concat(
    pd.read_csv(f, index_col="barcode").pipe(lambda d: d.set_axis(d["sample"] + "_" + d.index))
    for f in sorted((RESULTS_DIR / "card").glob("sample_*_CARD_proportions.csv"))
)
card = card.drop(columns=["sample", "pathology", "region"]).reindex(adata.obs_names)

stdecon = pd.read_csv(RESULTS_DIR / "stdeconvolve" / "group_proportions.csv", index_col="spot")
stdecon = stdecon.drop(columns=["sample", "pathology", "region"]).reindex(adata.obs_names)

stdecon.columns = stdecon.columns.str.replace("/", " ")  # HDF5 keys cannot contain "/"

adata.obsm["card"] = card.astype(np.float32)
adata.obsm["stdecon"] = stdecon.astype(np.float32)
tmp = DATASET_PATH.with_suffix(".tmp.h5ad")  # write a copy first, so a failed write leaves the dataset intact
adata.write_h5ad(tmp)
tmp.replace(DATASET_PATH)

for key, table in [("card", card), ("stdecon", stdecon)]:
    has = table.notna().all(axis=1)
    print(f'obsm["{key}"]: {table.shape[1]} columns, {has.sum()} of {len(table)} spots '
          f"({(~has).sum()} missing), row sums {table[has].sum(axis=1).min():.3f}-"
          f"{table[has].sum(axis=1).max():.3f}")
print(f"Saved {DATASET_PATH}")
