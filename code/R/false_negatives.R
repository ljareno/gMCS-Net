
# ==============================================================================
# False negatives shared by gMCS-Net and XGBoost
# ==============================================================================
#
# gMCS-Net and XGBoost miss largely the same essential (cell line, gene) pairs.
# This script characterises those shared false negatives (FN): which genes are
# involved, whether they lie close to the essentiality threshold, and which
# metabolic pathways the systematically missed genes belong to.
#
# STEPS
# -----
#   1-3. Load DepMap essentiality and the gMCS-Net and XGBoost test predictions.
#   4. FN of each model and FN shared by both models.
#   5. Genes involved in the shared FN (how many, and how often).
#   6. Are the shared FN close to the -0.6 threshold?
#   7. KEGG metabolic-pathway enrichment of the genes with systematic FN.
#
# OUTPUTS (folder out_dir)
#   fn_enrichment_KEGG.csv, plus tables printed to the console and a bar plot of
#   the essentiality of the shared FN.
# ==============================================================================


########## Libraries ##########

library(ggplot2)
library(clusterProfiler)
library(org.Hs.eg.db)


########## Parameters ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
base_dir <- '.'
pred_dir <- file.path(base_dir, 'results/cross-validation/sd5')
xgb_file <- file.path(base_dir, 'results/XGBoost/XGBoost_predictions.rds')
out_dir <- file.path(base_dir, 'results/false_negatives')

ess_cutoff <- -0.6 # DepMap: essential if score <= -0.6
cut_gMCSNet <- -0.682 # prediction cut-offs used in Figure 1 (recall 0.742)
cut_XGBoost <- -0.554

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)


########## 1. Data ##########

CRISPR <- as.matrix(read.delim(file.path(base_dir, 'data/CRISPR.txt'), header = FALSE))
genes_index <- read.delim(file.path(base_dir, 'data/genes_index.txt'), header = FALSE)
cell_index <- read.delim(file.path(base_dir, 'data/cell_index.txt'), header = FALSE)

# Rows = cell lines, columns = genes (ENSEMBL)
dimnames(CRISPR) <- list(cell_index$V1, genes_index$V1)

isEssential <- CRISPR <= ess_cutoff


########## 2. gMCS-Net (matrix aligned by name, as in metrics.R) ##########

gMCS_Net_pred <- CRISPR * NA

# Fill the cell line x gene matrix with the test 'delta' predictions of each fold
for (f in 1:5) {
  fold_data <- read.table(file.path(base_dir, sprintf('data/fold_%d_data.txt', f)),
                          header = TRUE, sep = '\t', stringsAsFactors = FALSE)
  test <- subset(fold_data, group == 'Test')
  test$pred <- read.table(file.path(pred_dir, sprintf('test_predictions_delta_fold%d_seed0.txt', f)))[[1]]
  test <- subset(test, gene != 'no_gene') # drop wild-type rows
  gMCS_Net_pred[cbind(match(test$cell_line, rownames(CRISPR)),
                      match(test$gene, colnames(CRISPR)))] <- test$pred
}


########## 3. XGBoost ##########

# Stored as genes x cell lines: transpose to cell lines x genes
XGB_pred <- t(readRDS(xgb_file)); dimnames(XGB_pred) <- dimnames(CRISPR)


########## 4. Shared false negatives ##########

# FN = essential in DepMap (<= -0.6) but NOT predicted as essential by the model
FN_gMCSNet <- isEssential & !(gMCS_Net_pred <= cut_gMCSNet)
FN_XGBoost <- isEssential & !(XGB_pred <  cut_XGBoost)
FN_shared <- FN_gMCSNet & FN_XGBoost # (cell line, gene) pairs missed by both models

# TP of both models (essential and correctly predicted by both), used only as a reference
TP_both <- isEssential & !FN_gMCSNet & !FN_XGBoost

# Overlap of the FN of both models; chi-squared test of independence of the two
# FN indicators among the essential pairs
overlap <- data.frame(FN_gMCSNet = sum(FN_gMCSNet), 
                      FN_XGBoost = sum(FN_XGBoost), 
                      FN_shared = sum(FN_shared),
                      pct_shared_of_gMCSNet = 100 * sum(FN_shared) / sum(FN_gMCSNet),
                      chisq_p = chisq.test(table(FN_gMCSNet[isEssential], FN_XGBoost[isEssential]))$p.value)


########## 5. Genes involved in the shared FN ##########

# Number of shared FN per gene = number of cell lines in which both models miss it
FN_per_gene <- colSums(FN_shared)
names(FN_per_gene) <- genes_index$V2

genes_FN <- sort(FN_per_gene[FN_per_gene > 0], decreasing = TRUE)
cat('Genes with at least one shared FN:', length(genes_FN), 'of', ncol(CRISPR), '\n')

# Distribution: how many genes appear once, 2-10 times, etc.
print(table(cut(genes_FN, c(0, 1, 10, 50, 100, 500, Inf),
                labels = c('1', '2-10', '11-50', '51-100', '101-500', '>500'))))
print(genes_FN)        # full list, from most to fewest FN

# How many genes account for most of the shared FN
cum <- cumsum(genes_FN) / sum(genes_FN)
cat('Genes accounting for 50% / 80% / 90% of the shared FN:',
    which(cum >= 0.5)[1], '/', which(cum >= 0.8)[1], '/', which(cum >= 0.9)[1], '\n')


########## 6. Are the shared FN close to the threshold? ##########

# All FN have essentiality <= -0.6 (they are essential in DepMap). The question is
# whether they lie just below the threshold (borderline calls) or far from it.
ess_FN <- CRISPR[FN_shared]

#### 6a. Per (cell line, gene) pair ####

# Percentage of the shared FN in each 0.05-wide essentiality bin
bins <- c(-Inf, seq(-1.5, ess_cutoff, by = 0.05))
bin_labels <- c('<= -1.5', paste0('(', head(bins[-1], -1), ', ', bins[-(1:2)], ']'))

distance <- data.frame(CRISPR_bin = factor(bin_labels, levels = bin_labels),
                       FN_shared_n = as.vector(table(cut(ess_FN, bins, labels = bin_labels))),
                       FN_shared_pct = round(100 * as.vector(prop.table(table(cut(ess_FN, bins, labels = bin_labels)))), 1))
print(distance)

cat('Median CRISPR: shared FN', round(median(ess_FN), 3),
    '| TP of both models', round(median(CRISPR[TP_both]), 3), '\n')
cat('% of shared FN above -0.7 / -0.8 / -1:',
    round(100 * mean(ess_FN > -0.7), 1), '/', round(100 * mean(ess_FN > -0.8), 1), '/',
    round(100 * mean(ess_FN > -1), 1), '\n')

# Fraction of the essential pairs in each bin that are missed by both models
bins_wide <- c(-Inf, -2, -1.5, -1, -0.8, -0.7, ess_cutoff)
print(round(100 * tapply(FN_shared[isEssential], cut(CRISPR[isEssential], bins_wide), mean), 1))

#ggplot(distance) + aes(x = CRISPR_bin, y = FN_shared_pct) +
#  geom_col(fill = '#C0504D') +
#  theme_minimal(base_size = 13) +
#  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
#  geom_text(aes(label = paste0(FN_shared_pct, '%')), vjust = -0.4, size = 3) +
#  labs(x = 'DepMap essentiality (CRISPR gene effect)',
#       y = 'Shared false negatives (%)') 


#### 6b. Per gene ####

# Median essentiality of the FN of each gene (genes with >= 10 FN, so that the
# median is reliable). Checks that the pattern is not driven by a few genes only.
genes_10 <- which(colSums(FN_shared) >= 10)
median_FN_gene <- sapply(genes_10, function(j) median(CRISPR[FN_shared[, j], j]))
names(median_FN_gene) <- genes_index$V2[genes_10]

cat('Genes with >= 10 FN:', length(genes_10), '\n')
print(table(cut(median_FN_gene, c(-Inf, -1, -0.8, -0.7, ess_cutoff))))


########## 7. Enrichment of the genes with systematic FN ##########

# Selected genes: essential in >= 10 cell lines and missed by both models in >= 50% of them
n_essential <- colSums(isEssential)
FN_rate <- colSums(FN_shared) / pmax(n_essential, 1)
selected <- n_essential >= 10 & FN_rate >= 0.5

cat('Selected genes:', sum(selected), '| % of the shared FN:',
    round(100 * sum(FN_shared[, selected]) / sum(FN_shared), 1), '\n')

selected_genes <- data.frame(SYMBOL = genes_index$V2[selected],
                             n_essential = n_essential[selected],
                             FN_shared = colSums(FN_shared)[selected],
                             FN_rate = round(FN_rate[selected], 3))
selected_genes <- selected_genes[order(-selected_genes$FN_shared), ]
print(selected_genes, row.names = FALSE)

# KEGG pathway enrichment against the 386 genes of the model as universe (requires internet)
universe <- as.character(genes_index$V3) # ENTREZ
kegg <- enrichKEGG(universe[selected], organism = 'hsa', universe = universe,
                   pvalueCutoff = 1, qvalueCutoff = 1, minGSSize = 3)
kegg <- as.data.frame(setReadable(kegg, OrgDb = org.Hs.eg.db, keyType = 'ENTREZID'))

# Keep only specific metabolic pathways (hsa00...): global maps and disease pathways
# are removed. The FDR is recomputed over these pathways.
kegg <- kegg[grepl('^hsa00', kegg$ID), ]
kegg$p.adjust <- p.adjust(kegg$pvalue, method = 'BH')

print(head(kegg[, c('Description', 'GeneRatio', 'BgRatio', 'p.adjust')], 10), row.names = FALSE)

#write.csv(kegg[, c('ID', 'Description', 'GeneRatio', 'BgRatio', 'pvalue', 'p.adjust', 'geneID')],
#          file.path(out_dir, 'fn_enrichment_KEGG.csv'), row.names = FALSE)
