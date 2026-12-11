# OSCC final project (Option 2)

## CARD deconvolution (Part 1)

Run from this folder:

```bash
Rscript R/01_card_all_samples.R   # CARD on all ten samples, starter-code settings (~25 min)
Rscript R/02_card_summary.R       # mean malignant proportion by region and pathology label
```

- `R/01_card_all_samples.R` is `Final project starter code CARD.R` looped over the ten samples, with the same settings, and every reference to sample_1 replaced by the sample being run.
- The only addition is for sample_3, which has image coordinates for only 476 of its 953 spots. Its count matrix is first matched to the coordinates using the instructor's code from the Dec 7 announcement. The result is identical to running the starter code with those lines added.
- `Rscript R/01_card_all_samples.R sample_3` reruns just that sample (about 20 s).
- Output: `results/card/<sample>_CARD_proportions.csv`, one row per spot with its pathology label, region label and the nine cell-type proportions.
- `R/02_card_summary.R` prints the summary numbers and writes `results/card/malignant_by_region.csv` and `results/card/malignant_by_sample_pathology.csv`.

## STdeconvolve (reference-free deconvolution)

`R/03_stdeconvolve.R` is the Homework 4 STdeconvolve code (same settings) looped over samples. Every sample is fitted over the Homework 4 range, K = 6–15:

```bash
Rscript R/03_stdeconvolve.R 6:15          # fit K = 6-15 on all ten samples (~50 min)
Rscript R/03_stdeconvolve.R 6:15 reuse    # choose K again from the saved models, no refitting (~2 min)
```

**Choosing K.** K is where the two lines of each sample's K-selection plot (`results/stdeconvolve/<sample>_K_selection.png`) meet:
- red: perplexity
- blue: number of topics with mean proportion below 5%

fitLDA rescales each line to 0–1 over the K range, so the meeting point depends on the range tested (6–15 here). The script computes it from the plotted values (`crossing_K`):
- going up from K = 6, it takes the first point where the lines touch or cross;
- if they cross between two K values, it takes the nearer one.

Log: `logs/03_stdeconvolve.log`.

| Sample | Patient | Spots | K | Alpha at K | Rare topics at K | Spots with one topic > 50% |
|---|---|---|---|---|---|---|
| sample_1 | P1 | 1,131 | 9 | 0.16 | 1 | 65% |
| sample_2 | P2 | 1,749 | 11 | 0.17 | 2 | 39% |
| sample_3 | P3 | 953 | 10 | 0.16 | 1 | 55% |
| sample_4 | P4 | 1,916 | 10 | 0.31 | 0 | 38% |
| sample_5 | P5 | 1,670 | 10 | 0.56 | 1 | 34% |
| sample_6 | P6 | 3,167 | 8 | 1.40 | 0 | 12% |
| sample_7 | P7 | 2,451 | 10 | 1.97 | 0 | 5% |
| sample_9 | P8 | 3,330 | 7 | 2.01 | 0 | 10% |
| sample_11 | P9 | 1,958 | 9 | 0.29 | 1 | 45% |
| sample_12 | P10 | 1,493 | 12 | 0.85 | 0 | 25% |

That is 96 topics in total. sample_1 gets K = 9, as in Homework 4.

- **sample_6 has two meeting points.** The lines touch at K = 8 and cross again between 13 and 14. The rule takes the first, K = 8, which is also sample_6's lowest perplexity.
- **sample_4 is a near tie.** Its lines cross at K = 10.49, so the nearer K is 10.
- **Samples 7 and 9 have no rare topics at any K.** Their blue line is flat at 0, so the lines meet where perplexity is lowest.
- **The lowest perplexity was not used.** It keeps falling as K grows and lands at K = 13–15 in seven samples. `<sample>_K_selection.csv` shows the K that every rule picks: columns `lines_meet`, `min_perplexity`, `perplexity_elbow` and `rare_topics_elbow`.
- **Samples 6, 7 and 9 fit less cleanly.** They have alpha > 1 at every K (shaded grey in the plot), which is STdeconvolve's sign of evenly mixed topics. Few of their spots are dominated by one topic. In samples 7 and 9, removing mitochondrial and ribosomal genes did not change this. Their topics are still interpretable (keratinocyte differentiation, normal mucosa, plasma cells, macrophages, glandular cells).
- **Topic numbers don't match between samples**, because topics are fitted per sample. `<sample>_top_genes.csv` lists each topic's top 10 genes by beta weight. Homework 4 (question 1.4) compares these with the markers in its Table 1.
- **All of sample_3's spots are deconvolved**, because STdeconvolve needs no coordinates. Only the pie-chart plot is limited to spots with coordinates.

### Topic names

`results/stdeconvolve/topic_labels.csv` names all 96 topics: sample, topic, label, groups and evidence.
- **79 topics** match the markers in Homework 4's Table 1 within their top 10 genes. sample_1 keeps its Homework 4 labels; its K = 9 model is identical to Homework 4's.
- **17 topics** have no Table 1 marker in their top 10. Their evidence is in `results/stdeconvolve/unmatched_topics.md`: top genes, where each topic sits in the pathology labels, its best match in the CARD single-cell reference, and published markers. Their names: differentiated or keratinizing epithelium (5), partial-EMT malignant cells (2), normal mucosa, glandular cells, macrophages, inflammatory epithelium and low quality (1 each), and mixtures (5).
- **Each label maps to one or more of 12 groups**: Activated basal, Differentiated, Inflammatory, Partial-EMT, Normal mucosa, Fibroblast, Endothelial, Macrophage, Plasma/B, Skeletal muscle, Glandular, Low quality. A "Mixture" of k groups gives 1/k of the topic's proportion to each group. The first five are epithelial.

### STdeconvolve and CARD against the pathology labels

```bash
python python/07_compare_deconvolution.py          # -> results/deconvolution_comparison/, results/stdeconvolve/group_proportions.csv
python python/08_add_deconvolution.py              # puts both into data/processed/oscc.h5ad as obsm["card"] and obsm["stdecon"]
```

The comparison uses the 19,283 labelled spots that both methods deconvolved. The AUROC is per sample, then averaged over samples that have at least 10 spots of each label; 0.5 is chance.

| Does the share pick out… | Test | CARD | STdeconvolve |
|---|---|---|---|
| Epithelial (CARD: Malignant) | SCC vs stroma, muscle and glandular stroma | 0.80 | **0.88** |
| Fibroblast | Stroma (LN + LP) vs SCC | **0.78** | 0.68 |
| Muscle (CARD: myocyte) | Muscle + LP muscle vs all other labels (3 samples) | **0.83** | 0.73 |
| Plasma/B (CARD: B cell) | LP stroma vs LN stroma (7 samples) | 0.61 | **0.67** |

- **CARD calls most spots malignant**, stroma included: its mean malignant share is 0.81 in lymphocyte-negative stroma, against an epithelial share of 0.34 from STdeconvolve (`mean_by_pathology.csv`).
- **Naming the 17 extra topics matters.** With only the Table 1 topics, 63% of sample_5's SCC spots, 51% of sample_9's and 45% of sample_12's would be unassigned. Naming them raises the epithelial AUROC for SCC in sample_5 from 0.71 to 0.93, in sample_9 from 0.61 to 0.83 and in sample_12 from 0.81 to 0.89 (`unmatched_topics_effect.csv`).
- Figures: `auroc.png`, `mean_by_pathology.png`, `maps_<sample>.png`.

## Classifiers (Parts 2 and 3)

The Python pipeline is in `python/`. It was copied from `../project/python` along with the dataset it reads, `data/processed/oscc.h5ad`. That dataset is built by `../project/R/01_export_visium.R` and `python/01_build_dataset.py`. It's kept locally only (it is in `.gitignore`).

Run from this folder (`pip install -r python/requirements.txt` first, or use `../project/.venv`):

```bash
python python/02_train_eval.py --features expr --model logreg    # linear baseline -> results/expr_logreg/
python python/02_train_eval.py --features expr --model svm_rbf   # SVM, RBF kernel -> results/expr_svm_rbf/
python python/02_train_eval.py --features expr --model rf        # random forest   -> results/expr_rf/ (~4 min)
python python/05_train_gnn.py                                    # GNN             -> results/expr_gnn/ (~45 min)
python python/05_train_gnn.py --no-graph                         # same network, no neighbours -> results/expr_mlp/
python python/05_train_gnn.py --layer gat                        # graph attention instead of the mean -> results/expr_gat/
bash logs/run_feature_sets.sh                                    # every model on the other feature sets (below)
python python/03_figures.py expr_rf                              # confusion matrix, per-patient F1, maps
python python/06_compare_models.py                               # -> results/model_comparison*.csv
python python/09_feature_importance.py                           # -> results/feature_importance/
python python/10_slide_figures.py --best expr_logreg             # -> results/slides/ (figures for the presentation)
python python/11_patient7.py                                     # -> results/patient7/ (why P7 fails)
python python/12_report_figures.py                               # -> results/report/ (report figures and tables)
```

Feature sets (`--features`; `python/oscc/features.py`):

| Name | Features |
|---|---|
| `expr` | 2,000 most variable genes (log1p SCT counts) |
| `expr_card` | the genes + 9 CARD proportions (`obsm["card"]`) |
| `expr_stdecon` | the genes + 12 STdeconvolve group proportions (`obsm["stdecon"]`) |
| `card`, `stdecon` | the proportions alone |

All models are evaluated the same way:
- Leave one patient out, 10 rounds.
- The 2,000 most variable genes, chosen from the training patients only.
- Settings tuned by patient-grouped 3-fold CV on the training patients.
- On this Mac (8 GB of RAM), `logs/run_feature_sets.sh` passes `--n-jobs 3`. With all 8 cores, the SVM runs used up memory and swap filled the disk.
- `06_compare_models.py` scores every run on the spots that all runs predicted. CARD has no proportions for 172 labelled sample_3 spots (no coordinates), so the comparison uses 10,112 of the 10,284 labelled spots. `--all-spots` scores each run on its own spots instead.
- Runs made with `../project`'s older CARD proportions are kept in `results/old_card_runs/` for reference.

Results on held-out patients, macro-F1 mean ± SD over the 10 patients, all runs scored on the same 10,112 spots (`results/model_comparison.csv`). Always guessing edge scores 0.23.

| Model | Genes | Genes + CARD | Genes + STdeconvolve | CARD alone | STdeconvolve alone |
|---|---|---|---|---|---|
| Logistic regression | 0.766 ± 0.126 | 0.770 ± 0.124 | 0.773 ± 0.124 | 0.304 ± 0.088 | 0.566 ± 0.129 |
| SVM, RBF kernel | 0.764 ± 0.142 | 0.765 ± 0.144 | 0.775 ± 0.135 | 0.312 ± 0.085 | 0.537 ± 0.151 |
| Random forest | 0.738 ± 0.170 | 0.727 ± 0.171 | 0.740 ± 0.168 | 0.495 ± 0.073 | 0.547 ± 0.133 |
| GNN | 0.748 ± 0.165 | 0.760 ± 0.122 | 0.749 ± 0.154 | – | – |
| GNN without neighbours (MLP) | 0.747 ± 0.137 | – | – | – | – |
| GNN with attention (GAT) | 0.675 ± 0.146 | – | – | – | – |

- Adding either set of proportions to the genes changes macro-F1 by about 0.01 (largest change 0.012). STdeconvolve raises all four models slightly (+0.001 to +0.010); CARD changes them by −0.011 to +0.012. The best run is the SVM with STdeconvolve, 0.775. The spread between patients (SD 0.12 to 0.17) is much larger than any gap between models or feature sets.
- STdeconvolve's 12 groups alone are far more informative than CARD's 9 cell types alone. CARD gives about 0.94 Malignant in nearly every tumour spot, so its proportions barely separate core, edge and transitory.
- **Does the graph help?** The same GNN without neighbours (`--no-graph`, `expr_mlp`) scores 0.747, the same as with them (0.748). Graph attention (`--layer gat`, `expr_gat`) scores 0.675 and fits the training patients less well (training macro-F1 0.87): like GCN, it mixes a spot with its neighbours through one shared weight, while GraphSAGE keeps a separate weight for the spot itself. GAT reused the GraphSAGE settings without its own tuning.
- P7 is the hardest patient for every run: its predictions shift one step outward (transitory called edge, core called transitory). `python/11_patient7.py` shows why: P7's core spots express the core genes only as strongly as other patients' transitory spots, and its transitory spots express the transitory genes less than other patients' edge spots; spot quality is typical (`results/patient7/`). The clinical table (`patient_data.pdf`) suggests why: P7 is the only poorly differentiated tumour, the core genes are differentiation genes, and the median core score of core spots follows the grade (well-differentiated P3 and P4: 1.53 and 2.17; moderate: 0.57–1.25; P7: 0.18). With one such tumour this is a hypothesis.
- Every model overfits: training macro-F1 is 0.95 to 1.00 for the gene models.

Per run (`results/model_comparison_per_patient.csv` has each patient):

| Run | Macro-F1, mean ± SD | Median | Worst | Balanced accuracy | Training macro-F1 |
|---|---|---|---|---|---|
| `expr_logreg` | 0.766 ± 0.126 | 0.782 | 0.462 (P7) | 0.776 | 0.947 |
| `expr_svm_rbf` | 0.764 ± 0.142 | 0.805 | 0.407 (P7) | 0.769 | 0.994 |
| `expr_rf` | 0.738 ± 0.170 | 0.786 | 0.294 (P7) | 0.752 | 0.960 |
| `expr_gnn` | 0.748 ± 0.165 | 0.791 | 0.340 (P7) | 0.770 | 0.997 |
| `expr_mlp` | 0.747 ± 0.137 | 0.772 | 0.463 (P7) | 0.766 | 0.992 |
| `expr_gat` | 0.675 ± 0.146 | 0.717 | 0.345 (P7) | 0.710 | 0.866 |
| `expr_card_logreg` | 0.770 ± 0.124 | 0.783 | 0.474 (P7) | 0.780 | 0.949 |
| `expr_card_svm_rbf` | 0.765 ± 0.144 | 0.805 | 0.401 (P7) | 0.768 | 0.998 |
| `expr_card_rf` | 0.727 ± 0.171 | 0.749 | 0.276 (P7) | 0.746 | 0.954 |
| `expr_card_gnn` | 0.760 ± 0.122 | 0.785 | 0.483 (P7) | 0.776 | 0.989 |
| `expr_stdecon_logreg` | 0.773 ± 0.124 | 0.790 | 0.479 (P7) | 0.783 | 0.949 |
| `expr_stdecon_svm_rbf` | 0.775 ± 0.135 | 0.803 | 0.425 (P7) | 0.779 | 0.981 |
| `expr_stdecon_rf` | 0.740 ± 0.168 | 0.776 | 0.290 (P7) | 0.756 | 0.960 |
| `expr_stdecon_gnn` | 0.749 ± 0.154 | 0.797 | 0.424 (P7) | 0.770 | 0.992 |
| `card_logreg` | 0.304 ± 0.088 | 0.311 | 0.138 (P8) | 0.441 | 0.346 |
| `card_svm_rbf` | 0.312 ± 0.085 | 0.313 | 0.173 (P8) | 0.453 | 0.373 |
| `card_rf` | 0.495 ± 0.073 | 0.516 | 0.317 (P7) | 0.532 | 0.840 |
| `stdecon_logreg` | 0.566 ± 0.129 | 0.548 | 0.372 (P9) | 0.630 | 0.689 |
| `stdecon_svm_rbf` | 0.537 ± 0.151 | 0.524 | 0.284 (P9) | 0.595 | 0.731 |
| `stdecon_rf` | 0.547 ± 0.133 | 0.587 | 0.331 (P8) | 0.593 | 0.879 |

### GNN details

- `python/oscc/gnn.py`: each tissue section is a graph with one node per spot (nc spots included as context, never classified) and edges between touching spots. Two GraphSAGE layers (mean over neighbours), 64 units, dropout 0.5, class-weighted loss. Node features: the 2,000 most variable genes, optionally plus the 9 CARD or 12 STdeconvolve proportions (`--features expr_card` / `expr_stdecon`), standardised.
- Evaluation is the same as `02_train_eval.py`: leave one patient out. The number of epochs is chosen by patient-grouped 3-fold CV on the nine training patients, and gene selection and scaling are refit in every split. The other settings are fixed in advance.
- With `--features expr_card`, sample_3's spots without coordinates (no CARD proportions) are not scored, as in `02_train_eval.py`, so P3 is scored on fewer spots.
- Each run takes about 45 min on this Mac (8 threads).
