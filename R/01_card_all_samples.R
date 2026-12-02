############################################################################
### CARD on all ten Visium samples, with the starter code's settings.
###
### Run from the final-project folder:
###     Rscript R/01_card_all_samples.R
###
### Steps 2-4 are "Final project starter code CARD.R", run once per sample
### instead of for sample_1 only. Nothing about the method is changed:
### TPM reference, SCT counts, imagecol/imagerow coordinates, minCountSpot = 2.
###
### One addition: CARD needs a location for every spot, and sample_3 has
### image coordinates for only 476 of its 953 spots, so spots without
### coordinates are dropped. This only affects sample_3.
###
### Output: results/card/<sample>_CARD_proportions.csv
###   one row per spot: barcode, sample, pathology label, region label,
###   then the CARD proportion of each of the nine cell types.
############################################################################

library(Seurat)
options(future.globals.maxSize = 1e+09)
library(CARD)
library(Matrix)

samples <- paste0("sample_", c(1, 2, 3, 4, 5, 6, 7, 9, 11, 12))
out_dir <- "results/card"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

######################################
### 2. Create scRNAseq reference (once, shared by all samples)
sc_expression <- as.matrix(read.table("CARD_single_cell_reference/sc_expression_TPM.tsv",
                                      row.names = 1, header = TRUE, check.names = FALSE))
sc_meta <- read.csv("CARD_single_cell_reference/sc_meta.csv",
                    row.names = 1, check.names = FALSE)
sc_meta <- sc_meta[colnames(sc_expression), ]

sc_reference <- CreateSeuratObject(
  counts = Matrix(sc_expression, sparse = TRUE),
  meta.data = sc_meta,
  project = "sc_reference"
)
sc_counts_all <- GetAssayData(sc_reference, assay = "RNA", layer = "counts")
rm(sc_expression, sc_reference)

for (sample_to_check in samples) {
  ######################################
  ### 1. Load one Visium sample
  load(file.path("Visium_data", paste0(sample_to_check, ".Robj")))
  Visium_Sample <- get(sample_to_check)

  ######################################
  ### 3. Match genes in the reference and Visium data
  vis_counts <- GetAssayData(Visium_Sample, assay = "SCT", layer = "counts")
  common_genes <- intersect(rownames(sc_counts_all), rownames(vis_counts))
  sc_counts <- sc_counts_all[common_genes, ]
  vis_counts <- vis_counts[common_genes, ]

  ### Prepare spatial coordinates
  coords <- GetTissueCoordinates(Visium_Sample)[, c("imagecol", "imagerow")]
  colnames(coords) <- c("x", "y")
  ### Added: keep only spots that have coordinates (only sample_3 is missing some)
  vis_counts <- vis_counts[, colnames(vis_counts) %in% rownames(coords)]
  coords <- coords[colnames(vis_counts), ]

  ######################################
  ### 4. Run CARD
  CARD_obj <- createCARDObject(
    sc_count = sc_counts,
    sc_meta = sc_meta,
    spatial_count = vis_counts,
    spatial_location = coords,
    ct.varname = "cellType",
    ct.select = unique(sc_meta$cellType),
    sample.varname = "patientID",
    minCountGene = 100,
    minCountSpot = 2)
  CARD_obj <- CARD_deconvolution(CARD_object = CARD_obj)

  ######################################
  ### 5. Save the proportions with each spot's pathology and region label
  deconProp <- CARD_obj@Proportion_CARD
  labels <- Visium_Sample@meta.data[rownames(deconProp), ]
  result <- data.frame(
    barcode   = rownames(deconProp),
    sample    = sample_to_check,
    pathology = labels$pathologist_anno.x,
    region    = labels$cluster_annotations,
    deconProp,
    check.names = FALSE
  )
  write.csv(result, file.path(out_dir, paste0(sample_to_check, "_CARD_proportions.csv")),
            row.names = FALSE)
  cat(sprintf("%-10s done: %d of %d spots\n", sample_to_check, nrow(result), ncol(Visium_Sample)))

  rm(list = sample_to_check)
}
