############################################################################
### STdeconvolve (reference-free deconvolution) on the Visium samples,
### with the Homework 4 code and settings, looped over samples.
###
### Run from the final-project folder:
###   Rscript R/03_stdeconvolve.R 6:15           fit K = 6-15 on all ten samples (~50 min)
###   Rscript R/03_stdeconvolve.R 6:15 reuse     pick K again from the saved models,
###                                              without refitting (~2 min)
###   Rscript R/03_stdeconvolve.R 6:15 sample_1  only the samples named
###
### Arguments, in any order, all optional:
###   a K range such as 6:15          default 6:15
###   sample names such as sample_1   default: all ten samples
###   how to pick K within the range  default: crossing
###     crossing    where the two lines of the K-selection plot meet (crossing_K below)
###     min         lowest perplexity (optimalModel(opt = "min"), as in Homework 4)
###     kneed       elbow of the perplexity curve
###     proportion  elbow of the number of rare topics
###   reuse           load models/<sample>_lda.rds (same K range) instead of refitting;
###                   the K-selection plot from the original fit is kept
###
### Steps for each sample (Homework 4 settings):
###   SCT counts -> cleanCounts(min.lib.size = 100)
###   -> restrictCorpus(removeAbove = 1, removeBelow = 0.05)
###   -> fitLDA over the K range -> pick K -> optimalModel
###   -> getBetaTheta(perc.filt = 0.05, betaScale = 1000)
###
### Output in results/stdeconvolve/:
###   <sample>_K_selection.csv  perplexity, rare topics and alpha for each K,
###                             and the K each rule picks
###   <sample>_K_selection.png  the same, as fitLDA plots it
###   <sample>_theta.csv        topic proportions per spot at the chosen K,
###                             with the pathology and region labels
###   <sample>_beta.csv         gene expression profile of each topic
###   <sample>_top_genes.csv    top 10 genes per topic (beta ranking), as in Homework 4 question 1.4
###   <sample>_topics.png       topic proportions on the tissue (pie charts)
###   models/<sample>_lda.rds   every fitted model, to pick another K without refitting
###
### Topics are fitted separately for each sample: topic 3 in one sample is
### not topic 3 in another. Annotate them (top genes) before comparing samples.
############################################################################

suppressMessages({
  library(Seurat)
  library(STdeconvolve)
  library(Matrix)
})

### ---- Arguments ----
args <- commandArgs(trailingOnly = TRUE)
k_arg <- grep("^[0-9]+:[0-9]+$", args, value = TRUE)
Ks <- if (length(k_arg)) {
  ends <- as.integer(strsplit(k_arg[1], ":")[[1]])
  ends[1]:ends[2]
} else 6:15
samples <- grep("^sample_[0-9]+$", args, value = TRUE)
if (!length(samples)) samples <- paste0("sample_", c(1, 2, 3, 4, 5, 6, 7, 9, 11, 12))
opt <- intersect(args, c("crossing", "min", "kneed", "proportion"))
opt <- if (length(opt)) opt[1] else "crossing"
reuse <- "reuse" %in% args

out_dir <- "results/stdeconvolve"
dir.create(file.path(out_dir, "models"), recursive = TRUE, showWarnings = FALSE)
n_cores <- min(length(Ks), max(1, parallel::detectCores() - 1))  # one K per core
cat(sprintf("STdeconvolve: K = %d-%d, K picked by '%s', %d samples, %s\n",
            min(Ks), max(Ks), opt, length(samples),
            if (reuse) "saved models" else paste(n_cores, "cores")))

### K where the two lines of fitLDA's K-selection plot meet. fitLDA rescales
### perplexity (red) and the number of rare topics (blue) to 0-1 over the K range
### (a flat line is drawn at 0) and joins the points with straight lines.
### Going up from the lowest K, the first point where the lines touch or cross is
### taken; if they cross between two K values, the nearer one is chosen (the lower
### one on a tie). The lines always meet: the red line reaches 0 at the lowest
### perplexity, where the blue line is at 0 or above.
crossing_K <- function(Ks, perplexity, n_rare) {
  rescale <- function(x) if (diff(range(x)) == 0) rep(0, length(x)) else (x - min(x)) / diff(range(x))
  gap <- rescale(perplexity) - rescale(n_rare)  # red line minus blue line
  for (i in seq_along(Ks)) {
    if (gap[i] == 0) return(Ks[i])                         # the lines touch at this K
    if (i < length(Ks) && gap[i] * gap[i + 1] < 0) {       # they cross before the next K
      at <- Ks[i] + (Ks[i + 1] - Ks[i]) * gap[i] / (gap[i] - gap[i + 1])
      return(if (at - Ks[i] <= Ks[i + 1] - at) Ks[i] else Ks[i + 1])
    }
  }
}

for (sample_name in samples) {
  start <- Sys.time()

  ######################################
  ### 1. Load one Visium sample
  load(file.path("Visium_data", paste0(sample_name, ".Robj")))
  # TODO: this line isn't present in the assignment 4
  Visium_Sample <- get(sample_name)

  ######################################
  ### 2. Counts and spot coordinates (as in Homework 4)
  # TODO: this line uses assay but the assignment4 doesnt use assay="SCT"
  Visium_count_matrix <- GetAssayData(Visium_Sample, assay = "SCT", layer = "counts")
  spatial_coords <- GetTissueCoordinates(Visium_Sample, scale = NULL, cols = c("imagecol", "imagerow"))
  spatial_coords <- spatial_coords[match(colnames(Visium_count_matrix), rownames(spatial_coords)), ]
  #TODO: this line isn't present in assignment 4
  rownames(spatial_coords) <- colnames(Visium_count_matrix)  # NA rows: spots without coordinates
  colnames(spatial_coords) <- c("x", "y")

  ######################################
  ### 3. Remove spots with too few reads, keep overdispersed genes
  counts <- cleanCounts(counts = Visium_count_matrix, min.lib.size = 100,
                        min.reads = 1, min.detected = 1)
  corpus <- restrictCorpus(counts, removeAbove = 1.0, removeBelow = 0.05)

  ######################################
  ### 4. Fit an LDA model for every K. fitLDA plots perplexity and the
  ###    number of rare topics (mean proportion < 5%) against K.
  ###    With "reuse", load the models an earlier run saved instead.
  model_file <- file.path(out_dir, "models", paste0(sample_name, "_lda.rds"))
  if (reuse) {
    ldas <- readRDS(model_file)
    if (!identical(as.integer(names(ldas$models)), Ks)) {
      stop(model_file, " has K = ", paste(names(ldas$models), collapse = ","),
           ", not ", min(Ks), "-", max(Ks), ". Run without 'reuse' to refit.")
    }
  } else {
    # TODO: this line isn't present in assignment 4
    png(file.path(out_dir, paste0(sample_name, "_K_selection.png")), width = 2400, height = 1600, res = 300)
    ldas <- fitLDA(t(as.matrix(corpus)), Ks = Ks, ncores = n_cores, plot = TRUE, verbose = FALSE)
    invisible(dev.off())
    saveRDS(ldas, model_file)
  }

  ### Pick K. An elbow needs at least three K values; with no elbow, fall back to "min".
  cross_K <- crossing_K(Ks, ldas$perplexities, ldas$numRare)
  optLDA <- if (opt == "crossing") optimalModel(models = ldas, opt = cross_K) else
    tryCatch(optimalModel(models = ldas, opt = opt), error = function(e) {
      message(sample_name, ": no '", opt, "' K found, using the lowest perplexity instead")
      optimalModel(models = ldas, opt = "min")
    })
  chosen_K <- optLDA@k

  k_table <- data.frame(
    sample = sample_name,
    K = Ks,
    perplexity = ldas$perplexities,
    n_rare_topics = ldas$numRare,                    # topics with mean proportion < 5%
    alpha = sapply(ldas$models, slot, "alpha"),      # STdeconvolve flags alpha > 1 as a poor fit
    perplexity_elbow = Ks %in% ldas$kneedOptK,
    min_perplexity = Ks %in% ldas$minOptK,
    rare_topics_elbow = Ks %in% ldas$ctPropOptK,
    lines_meet = Ks == cross_K,
    chosen = Ks == chosen_K
  )
  write.csv(k_table, file.path(out_dir, paste0(sample_name, "_K_selection.csv")), row.names = FALSE)

  ######################################
  ### 5. Topic proportions (theta) and topic gene profiles (beta)
  results <- getBetaTheta(optLDA, perc.filt = 0.05, betaScale = 1000)
  deconProp <- results$theta
  deconGexp <- results$beta
  topics <- paste0("topic_", colnames(deconProp))
  colnames(deconProp) <- topics
  rownames(deconGexp) <- topics

  labels <- Visium_Sample@meta.data[rownames(deconProp), ]
  write.csv(data.frame(barcode = rownames(deconProp), sample = sample_name, K = chosen_K,
                       pathology = labels$pathologist_anno.x,
                       region = labels$cluster_annotations,
                       deconProp, check.names = FALSE),
            file.path(out_dir, paste0(sample_name, "_theta.csv")), row.names = FALSE)
  write.csv(data.frame(topic = topics, deconGexp, check.names = FALSE),
            file.path(out_dir, paste0(sample_name, "_beta.csv")), row.names = FALSE)

  top_genes <- apply(deconGexp, 1, function(g) paste(names(sort(g, decreasing = TRUE))[1:10], collapse = ", "))
  write.csv(data.frame(topic = topics, top_genes = top_genes),
            file.path(out_dir, paste0(sample_name, "_top_genes.csv")), row.names = FALSE)

  ######################################
  ### 6. Topic proportions on the tissue (spots with coordinates only)
  located <- rownames(deconProp)[!is.na(spatial_coords[rownames(deconProp), "x"])]
  png(file.path(out_dir, paste0(sample_name, "_topics.png")), width = 2500, height = 2500, res = 300)
  print(vizAllTopics(deconProp[located, ], spatial_coords[located, ], r = 100, showLegend = TRUE))
  invisible(dev.off())

  show_k <- function(k) if (length(k)) paste(k, collapse = "/") else "none"
  cat(sprintf("%-10s %4d spots, %4d genes, K = %2d (lines meet %d, lowest perplexity %s, perplexity elbow %s, rare-topic elbow %s)  %.1f min\n",
              sample_name, nrow(deconProp), nrow(corpus), chosen_K, cross_K, show_k(ldas$minOptK),
              show_k(ldas$kneedOptK), show_k(ldas$ctPropOptK),
              as.numeric(difftime(Sys.time(), start, units = "mins"))))
  rm(list = sample_name)
}
