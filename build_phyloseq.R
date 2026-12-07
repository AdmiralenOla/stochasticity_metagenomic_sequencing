#!/usr/bin/env Rscript
# Build phyloseq objects from the TSVs produced by prepare_phyloseq_inputs.py.
#
# Usage:
#   Rscript build_phyloseq.R <input-dir> <output-dir>
#
# Discovers every "{prefix}_otu.tsv" in <input-dir>, pairs each with its
# matching "{prefix}_taxonomy.tsv", attaches the shared "sample_data.tsv",
# and writes "<output-dir>/{prefix}.rds" — one phyloseq object per tool.

suppressPackageStartupMessages({
  library(phyloseq)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: build_phyloseq.R <input-dir> <output-dir>")
}
indir  <- args[1]
outdir <- args[2]
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

sd_path <- file.path(indir, "sample_data.tsv")
if (!file.exists(sd_path)) {
  stop(sprintf("sample_data.tsv not found in %s", indir))
}
sd_df <- read.delim(sd_path, header = TRUE, check.names = FALSE,
                    stringsAsFactors = FALSE)
rownames(sd_df) <- sd_df$sample_id
sd_df$sample_id <- NULL
# Coerce is_negative to logical (Python writes 'TRUE'/'FALSE' strings).
if ("is_negative" %in% colnames(sd_df)) {
  sd_df$is_negative <- toupper(as.character(sd_df$is_negative)) == "TRUE"
}

otu_files <- list.files(indir, pattern = "_otu\\.tsv$", full.names = FALSE)
if (length(otu_files) == 0) {
  stop(sprintf("no '*_otu.tsv' files found in %s", indir))
}

build_one <- function(otu_filename) {
  prefix <- sub("_otu\\.tsv$", "", otu_filename)

  otu_path <- file.path(indir, paste0(prefix, "_otu.tsv"))
  tax_path <- file.path(indir, paste0(prefix, "_taxonomy.tsv"))
  if (!file.exists(tax_path)) {
    warning(sprintf("[%s] missing taxonomy file; skipping", prefix))
    return(invisible(NULL))
  }

  otu_df <- read.delim(otu_path, header = TRUE, check.names = FALSE,
                       stringsAsFactors = FALSE,
                       colClasses = c(taxid = "character"))
  rownames(otu_df) <- otu_df$taxid
  otu_df$taxid <- NULL
  otu_mat <- as.matrix(otu_df)
  mode(otu_mat) <- "numeric"

  tax_df <- read.delim(tax_path, header = TRUE, check.names = FALSE,
                       stringsAsFactors = FALSE,
                       colClasses = c(taxid = "character"))
  rownames(tax_df) <- tax_df$taxid
  tax_df$taxid <- NULL
  tax_mat <- as.matrix(tax_df)

  # Subset sample_data to the OTU table's columns (in the same order).
  missing_samples <- setdiff(colnames(otu_mat), rownames(sd_df))
  if (length(missing_samples) > 0) {
    warning(sprintf("[%s] %d OTU columns missing from sample_data: %s",
                    prefix, length(missing_samples),
                    paste(head(missing_samples, 5), collapse = ", ")))
  }
  sd_sub <- sd_df[colnames(otu_mat), , drop = FALSE]

  ps <- phyloseq(
    otu_table(otu_mat, taxa_are_rows = TRUE),
    tax_table(tax_mat),
    sample_data(sd_sub)
  )

  out_path <- file.path(outdir, paste0(prefix, ".rds"))
  saveRDS(ps, out_path)
  cat(sprintf("[info] %s: %d taxa x %d samples (%d negative) -> %s\n",
              prefix, ntaxa(ps), nsamples(ps),
              sum(sample_data(ps)$is_negative, na.rm = TRUE),
              out_path))
  invisible(ps)
}

for (f in otu_files) build_one(f)
