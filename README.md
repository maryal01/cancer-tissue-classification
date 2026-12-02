# OSCC final project (Option 2)

## CARD deconvolution (Part 1)

Run from this folder:

```bash
Rscript R/01_card_all_samples.R   # CARD on all ten samples, starter-code settings (~25 min)
Rscript R/02_card_summary.R       # mean malignant proportion by region and pathology label
```

- `R/01_card_all_samples.R` is `Final project starter code CARD.R` looped over the ten samples, with the same settings. The only addition is that spots without image coordinates are dropped, because CARD needs a location for every spot. Only sample_3 has such spots: it has coordinates for 476 of its 953.
- Output: `results/card/<sample>_CARD_proportions.csv`, one row per spot with its pathology label, region label and the nine cell-type proportions.
- `R/02_card_summary.R` prints the summary numbers and writes `results/card/malignant_by_region.csv` and `results/card/malignant_by_sample_pathology.csv`.

## Graph neural network (Part 2)

Only the GNN files are in `python/` so far; the rest of the Python pipeline is still in `../project/python`. Copy it in without overwriting them (`-n` keeps existing files):

```bash
cp -Rn ../project/python/ python/
pip install -r python/requirements.txt   # now includes torch
```

With `data/processed/oscc.h5ad` built (`python/01_build_dataset.py`), run from this folder:

```bash
python python/05_train_gnn.py                    # gene expression only        -> results/expr_gnn/
python python/05_train_gnn.py --features both    # + CARD proportions          -> results/both_gnn/
python python/05_train_gnn.py --no-graph         # same network, no neighbours -> results/expr_mlp/
python python/03_figures.py expr_gnn             # confusion matrix, per-patient F1, maps
```

- `python/oscc/gnn.py`: each tissue section is a graph with one node per spot (nc spots included as context, never classified) and edges between touching spots. Two GraphSAGE layers (mean over neighbours), 64 units, dropout 0.5, class-weighted loss. Node features: the 2,000 most variable genes, optionally plus the nine CARD proportions, standardised.
- Evaluation is the same as `02_train_eval.py`: leave one patient out. The number of epochs is chosen by patient-grouped 3-fold CV on the nine training patients, and gene selection and scaling are refit in every split. The other settings are fixed in advance.
- With `--features both`, sample_3's spots without coordinates (no CARD proportions) are not scored, as in `02_train_eval.py`, so P3 is scored on fewer spots.
- Each run takes about 45 min on this Mac (8 threads).
