"""Step 3 (Python): combine the R exports into one file, data/processed/oscc.h5ad.

Run from the project folder:  python python/01_build_dataset.py
Re-run it after R/02_run_card.R so the CARD proportions are included.
"""

import pandas as pd

from oscc import CLASSES, DATASET_PATH
from oscc.data import build_dataset

adata = build_dataset()
adata.write_h5ad(DATASET_PATH, compression="gzip")

print(adata)
print("\nCARD proportions included:", "card" in adata.obsm)
print("\nSpots per patient and region:")
counts = pd.crosstab(adata.obs["patient"], adata.obs["region"])
print(counts[CLASSES + ["nc"]].to_string())
print(f"\nSaved {DATASET_PATH}")
