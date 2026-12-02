############################################################################
### Summarise the CARD results: how much of each spot CARD calls malignant,
### by region label and by pathology label.
###
### Run from the final-project folder, after R/01_card_all_samples.R:
###     Rscript R/02_card_summary.R
###
### "Mean malignant" = the average of CARD's Malignant proportion over the
### spots in a group. "All samples" means every spot of the ten samples
### pooled together.
###
### Prints the numbers and writes two tables to results/card/:
###   malignant_by_region.csv            per sample and all samples pooled
###   malignant_by_sample_pathology.csv  per sample x pathology label
############################################################################

files <- list.files("results/card", pattern = "_CARD_proportions\\.csv$", full.names = TRUE)
spots <- do.call(rbind, lapply(files, function(f) {
  read.csv(f, check.names = FALSE)[, c("sample", "pathology", "region", "Malignant")]
}))
spots$pathology[is.na(spots$pathology)] <- "Unlabelled"
sample_order <- paste0("sample_", c(1, 2, 3, 4, 5, 6, 7, 9, 11, 12))
spots$sample <- factor(spots$sample, levels = intersect(sample_order, spots$sample))

summarise <- function(groups) {
  out <- aggregate(spots["Malignant"], by = groups, FUN = mean)
  out$n_spots <- aggregate(spots["Malignant"], by = groups, FUN = length)$Malignant
  out$mean_malignant_pct <- round(100 * out$Malignant, 1)
  out$Malignant <- NULL
  out
}

### ---- 1. Region labels (core / edge / transitory / nc) ----
by_region_all <- summarise(list(region = spots$region))
by_region_sample <- summarise(list(sample = spots$sample, region = spots$region))
by_region_all$sample <- "all samples"
by_region <- rbind(by_region_sample, by_region_all[, names(by_region_sample)])
write.csv(by_region, "results/card/malignant_by_region.csv", row.names = FALSE)

cat("\n1. Mean malignant proportion by region, all samples pooled\n")
print(by_region_all[match(c("core", "edge", "transitory", "nc"), by_region_all$region),
                    c("region", "n_spots", "mean_malignant_pct")], row.names = FALSE)

### ---- 2. Pathology labels, per sample ----
by_path <- summarise(list(sample = spots$sample, pathology = spots$pathology))
by_path <- by_path[order(by_path$sample, -by_path$n_spots), ]
write.csv(by_path, "results/card/malignant_by_sample_pathology.csv", row.names = FALSE)

stroma_labels <- c("Lymphocyte Negative Stroma", "Lymphocyte Positive Stroma")
cat("\n2. Mean malignant proportion in stroma spots, per sample\n")
cat("   (stroma = 'Lymphocyte Negative Stroma' or 'Lymphocyte Positive Stroma')\n")
is_stroma <- spots$pathology %in% stroma_labels
stroma <- aggregate(spots$Malignant[is_stroma], by = list(sample = spots$sample[is_stroma]), FUN = mean)
stroma$n_spots <- as.vector(table(spots$sample[is_stroma])[as.character(stroma$sample)])
stroma$mean_malignant_pct <- round(100 * stroma$x, 1)
print(stroma[, c("sample", "n_spots", "mean_malignant_pct")], row.names = FALSE)

### ---- 3. Non-cancerous mucosa ----
is_mucosa <- spots$pathology == "Non-cancerous Mucosa"
cat(sprintf("\n3. Spots labelled 'Non-cancerous Mucosa': mean malignant %.1f%% (n = %d, in %s)\n",
            100 * mean(spots$Malignant[is_mucosa]), sum(is_mucosa),
            paste(unique(as.character(spots$sample[is_mucosa])), collapse = " and ")))

cat("\nFull tables: results/card/malignant_by_region.csv, results/card/malignant_by_sample_pathology.csv\n")
