############################################################################
### This is the starter code for BIOL595/CS593 final project
############################################################################

#Load libraries
library(Seurat)
library(ggplot2)
options(future.globals.maxSize = 1e+09)
library(CARD)
library(Matrix)

######################################
### 1. Load one Visium sample
load("Visium_data/sample_1.Robj")
Visium_Sample <- sample_1

sample_to_check <- "sample_1"
######################################
### 2. Create scRNAseq reference
sc_expression <- as.matrix(read.table("CARD_single_cell_reference/sc_expression_TPM.tsv",
                            row.names = 1, header=TRUE, check.names = FALSE))
sc_meta <- read.csv("CARD_single_cell_reference/sc_meta.csv",
                    row.names = 1, check.names = FALSE)
sc_meta <- sc_meta[colnames(sc_expression), ]

### Construct a Seurat object for the scRNAseq reference
sc_reference <- CreateSeuratObject(
  counts = Matrix(sc_expression, sparse = TRUE),
  meta.data = sc_meta,
  project = "sc_reference"
)
sc_counts <- GetAssayData(sc_reference, assay = "RNA", layer = "counts")

######################################
### 3. Match genes in the reference and Visium data
# Use the original Spatial counts
vis_counts <- GetAssayData(Visium_Sample, assay = "SCT", layer = "counts")
common_genes <- intersect(rownames(sc_counts), rownames(vis_counts))

sc_counts <- sc_counts[common_genes, ]
vis_counts <- vis_counts[common_genes, ]

### Prepare spatial coordinates
# For standard Visium images, x = image column and y = image row.
coords <- GetTissueCoordinates(sample_1)[, c("imagecol", "imagerow")]
colnames(coords) <- c("x", "y")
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
### 5. Save and visualize the results
deconProp <- CARD_obj@Proportion_CARD
write.csv(deconProp, paste0(sample_to_check,"_CARD_proportions.csv"))
saveRDS(CARD_obj, paste0(sample_to_check,"_CARD_result.rds"))

p1 <- CARD.visualize.pie(proportion = deconProp,
  spatial_location = CARD_obj@spatial_location)

print(p1)
######################################
### Useful code

### Obtain the pathology label for evaluating deconvolution
pathology_label <- Visium_Sample@meta.data$pathologist_anno.x
unique(pathology_label)
### [1] "Lymphocyte Negative Stroma" "SCC"                        "Muscle"                    
### [4] "Lymphocyte Positive Stroma"

### Obtain the spot region label ()
spot_region_label <- Visium_Sample@meta.data$cluster_annotations
unique(spot_region_label) 
### nc         edge       transitory      core    
