# OSCC regional classification (Option 2)

Classifies Visium spots from ten OSCC patients (Arora et al. 2023) as tumor core, edge or transitory, tested on patients the model has never seen. Report: `report/report.tex`. Slides: `presentation/`.

Patients: P1–P7 = sample_1–7, P8 = sample_9, P9 = sample_11, P10 = sample_12.

## Run order

Run from this folder. Python packages: `pip install -r python/requirements.txt`. The dataset `data/processed/oscc.h5ad` is built by `../project/R/01_export_visium.R` and `python/01_build_dataset.py`; it is not in git.

```bash
# 1. Deconvolution
Rscript R/01_card_all_samples.R             # CARD on all ten samples (~25 min)
Rscript R/02_card_summary.R                 # malignant share by region and pathology label
Rscript R/03_stdeconvolve.R 6:15            # STdeconvolve, K = 6-15 per sample (~50 min); add "reuse" to re-pick K only
python python/07_compare_deconvolution.py   # both methods vs pathology -> results/deconvolution_comparison/
python python/08_add_deconvolution.py       # adds both sets of proportions to the dataset

# 2. Classifiers, leave one patient out
python python/02_train_eval.py --features expr --model logreg   # also --model svm_rbf, rf
python python/05_train_gnn.py                                   # GraphSAGE GNN (~45 min); --no-graph = MLP, --layer gat = GAT
bash logs/run_feature_sets.sh                                   # every model on every feature set

# 3. Comparison, interpretation, figures
python python/06_compare_models.py          # -> results/model_comparison*.csv
python python/09_feature_importance.py      # -> results/feature_importance/
python python/11_patient7.py                # -> results/patient7/ (why P7 fails)
python python/03_figures.py expr_logreg     # confusion matrix, per-patient F1, maps
python python/10_slide_figures.py --best expr_logreg   # -> results/slides/
python python/12_report_figures.py          # -> results/report/
```

## Deconvolution

- **CARD:** `Final project starter code CARD.R` looped over the ten samples with the same settings. sample_3 has coordinates for only 476 of its 953 spots, so its counts are first matched to them with the instructor's code (Dec 7 announcement). Output: `results/card/`.
- **STdeconvolve:** the Homework 4 code and settings, looped over samples. K is where the perplexity and rare-topic lines of each sample's K-selection plot meet: the first meeting going up from K = 6, or the nearer K if they cross between two values. This gives K = 7–12 and 96 topics; sample_1 gets K = 9, as in Homework 4. The K that other rules would pick: `results/stdeconvolve/<sample>_K_selection.csv`.
- **Topic names** (`results/stdeconvolve/topic_labels.csv`): 79 topics have a Homework 4 Table 1 marker in their top 10 genes. The other 17 were named from their top genes, where they sit in the pathology labels, their closest CARD reference cell type and published markers (`unmatched_topics.md`). Names map to 12 groups; a mixture of k groups gives 1/k to each.
- Samples 6, 7 and 9 have alpha > 1 at every K, so their topics are evenly mixed.

## Evaluation

- Feature sets (`--features`): `expr` (2,000 most variable genes, log1p SCT counts), `expr_card` (+ 9 CARD proportions), `expr_stdecon` (+ 12 STdeconvolve groups), and `card` or `stdecon` alone.
- Ten folds, each holding out one patient. Gene selection, scaling and tuning (patient-grouped 3-fold CV) use only the training patients. Classes are weighted by inverse frequency.
- Metric: macro-F1 averaged over held-out patients (always guessing edge gives 0.23). All runs are scored on the same 10,112 spots, because CARD has no proportions for 172 labeled sample_3 spots without coordinates.
- GNN (`python/oscc/gnn.py`): one graph per section, touching spots linked, nc spots as unlabeled context. Two GraphSAGE layers, 64 units, dropout 0.5; only the number of epochs is tuned.
- On an 8 GB Mac, `run_feature_sets.sh` uses `--n-jobs 3`; with all cores the SVM runs ran out of memory.

## Results

Macro-F1 on held-out patients, mean ± SD over the ten patients (every run, with more metrics: `results/model_comparison.csv`).

| Model | Genes | + CARD | + STdeconvolve | CARD alone | STdeconvolve alone |
|---|---|---|---|---|---|
| Logistic regression | 0.766 ± 0.13 | 0.770 ± 0.12 | 0.773 ± 0.12 | 0.304 | 0.566 |
| SVM (RBF) | 0.764 ± 0.14 | 0.765 ± 0.14 | **0.775 ± 0.13** | 0.312 | 0.537 |
| Random forest | 0.738 ± 0.17 | 0.727 ± 0.17 | 0.740 ± 0.17 | 0.495 | 0.547 |
| GNN (GraphSAGE) | 0.748 ± 0.16 | 0.760 ± 0.12 | 0.749 ± 0.15 | – | – |
| GNN without neighbors (MLP) | 0.747 ± 0.14 | – | – | – | – |
| GNN with attention (GAT) | 0.675 ± 0.15 | – | – | – | – |

- Adding proportions changes macro-F1 by at most 0.012, while the SD between patients is 0.12–0.17, so no model or feature set is clearly better.
- The graph adds nothing: the same network without neighbors scores 0.747 against 0.748.
- CARD calls nearly every spot malignant (mean share 0.94 in SCC, 0.81 in stroma). STdeconvolve's epithelial share matches the pathology labels better (AUROC 0.88 vs 0.80).
- P7 is the hardest patient for every run; its spots are read one step outward. It is the only poorly differentiated tumor, and the core genes are differentiation genes. With one such patient, this is a hypothesis.
- `results/old_card_runs/` holds earlier runs made with an older CARD output, kept for reference.
