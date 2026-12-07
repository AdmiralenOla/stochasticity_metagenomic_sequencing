# stochasticity_metagenomic_sequencing
Scripts to analyse the stochasticity in metagenomic shotgun-sequencing data

## Scripts

### SAMPLE PROCESSING

**bracken_cutoff.py** - Script for running Bracken on Kraken2 files using a fixed percentage threshold.

---

### BUILDING ABUNDANCE TABLES

**build_unified_tsv.py** - Script for building experiment-level abundance tables per tool.

**build_kraken_only_tsv.py** - Script for building Kraken2 abundance tables, used specifically for rarefied data.

**inject_zymo_std.py** - Script for "injecting" a Zymobiomics community standard mock sample into an abundance table.

---

### DECONTAMINATION

**apply_decontam_results.py** - Script for removing taxa that have been flagged as contaminants by decontam.

**build_master_contaminant_list.py** - Script for building a table overview over contaminant taxa. Iterates over classifiers and decontamination schemes.

**build_phyloseq.R** - R script for building phyloseq objects, e.g. per-tool getting OTU + taxonomy + sample metadata into objects usable by the program decontam. 

**decontaminate_unified_tsv.py** - Script for removing taxa from experiment-level abundance tables.

**prepare_phyloseq_inputs.py** - Script for converting abundance tables to OTU tables and taxonomy tables that can be further converted into Phyloseq objects.

---

### STATISTICAL ANALYSIS

**get_biom_distances.py** - Script for computing modified weighted UniFrac distances between all samples from abundance tables.

**score_decontamination.py** - Script for scoring the impact of decontamination schemes

**score_pair_recovery.py** - Script for scoring how well the sample-pair structure is recovered in abundance tables post-decontamination

**trie_creation.py** - Script for creating a trie covering taxonomy IDs present in an abundance table, with edge weights set according to canonical ranks. Used to create the modified weighted UniFrac distances.

---

### FIGURES

**analyze_16s_copy_number.py** - Figure S1: Plots (A) within-pair log10 of 16S copy number (B) within-pair mean log10 16S copy number by log10 fold change with regression line showing correlation (C) within-pair log10 of DNA yield (ng/ul) (D) within-pair mean log10 DNA yield by log10 fold change with regression line showing correlation (E) 16S copies vs DNA yield (F) qPCR residual from E (absolute deviation from regression line) vs fraction of bacterial reads.

**plot_completeness_vs_depth.py** - Figure S3. By within-pair mean taxa abundance, plot (A) Probability that taxon is missing in exactly one replicate (B) Probability that taxon is missing in both replicates (C) Probability that taxon is missing in one OR both replicates.

**plot_cv2_regimes.py** - Figure 3. Plots within-pair mean taxon abundance vs within-pair CV² (median per bin), with IQR shading, per tool.

**plot_decontamination_effect.py** - Figure S2. Plots taxon abundance in negative control samples before decontamination and after each decontamination scheme.

**plot_detection_failure_rate.py** - Figure 4, panel A. Plots detection failure rate (probability of missing taxon, i.e. CV²=2) in abundance bin.

**plot_distances_PCOA.py** - Figure 2, panel C. Plots a Seaborn clustermap heatmap from sample pairwise distances.

**plot_dna_vs_stochasticity.py** - Figure 2, panel B. Plots within-pair Bray-Curtis distances by mean sample DNA input.

**plot_pair_concordance.py** - Figure 2, panel A. Violin plots of within-pair vs between-pair distances. 

**plot_zymo_composition.py** - Figure 1. Plots per-tool abundance classification of the positive control samples.


