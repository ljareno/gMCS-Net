
# ==============================================================================
# General vs selective essentiality
# ==============================================================================
#
# The essentiality of a gene in a cell line can be split into three additive parts:
#
#   essentiality(gene, cell line) = mean of the gene over all cell lines -> GENERAL (gene) part
#                                 + deviation of the lineage mean from it -> LINEAGE-DEPENDENT part
#                                 + remaining deviation of the cell line -> WITHIN-LINEAGE part
#
# Example: a gene essential only in melanomas has a moderate overall mean (general part), a negative
# deviation in melanoma and a positive one in the other lineages (lineage part), and small
# differences between individual melanoma cell lines (within-lineage part).
#
# Global metrics over all (cell line, gene) pairs are dominated by the general part. This script
# quantifies how much of the DepMap variance lies in each part and measures how well each model
# predicts each part separately, i.e. how well it captures the selective (cell-line-specific)
# component of essentiality. gMCS-Net and XGBoost are compared with two baselines that do not use
# expression:
#   - GeneMean: predicts, for each gene, its mean essentiality in the training cell lines.
#   - GeneMean+Lineage: predicts the mean of the gene in the training cell lines of the same lineage.
#
# Inputs: DepMap CRISPR essentiality, cell line metadata (lineage), the 5-fold cross-validation
#   test predictions of gMCS-Net (final configuration 'sd5') and the XGBoost predictions saved by
#   metrics.R.
#
# Outputs (in out_dir):
#   table1_global_metrics.csv: Global metrics of all models (Pearson, Spearman, AUROC, AUPRC, PPV)
#   table2_variance_DepMap.csv: % of the DepMap variance in the general / lineage / within-lineage parts
#   table3_components.csv: Correlation and spread of each part, by model and gene class
#   fig_components.pdf: Bar plot summarising the correlations of table 3
#   table4_selective_signal.csv: Interaction correlation and partial correlation given the lineage
# ==============================================================================


########## Libraries ##########

library(readxl)
library(ROCR)
library(ggplot2)


########## Parameters ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
base_dir <- '.' # repository folder
pred_dir <- file.path(base_dir, 'results/cross-validation/sd5') # final gMCS-Net predictions
xgb_file <- file.path(base_dir, 'results/XGBoost/XGBoost_predictions.rds') # saved by metrics.R
out_dir <- file.path(base_dir, 'results/general_vs_selective') # output folder

ess_cutoff <- -0.6 # DepMap: essential if the essentiality score is <= -0.6
target_recall <- 0.742 # common recall at which the PPV of the models is compared
min_lineage <- 10 # lineages with fewer cell lines are grouped into 'Other'

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)


########## 1. Experimental data (DepMap) ##########

# Essentiality matrix: rows = cell lines, columns = genes
CRISPR <- as.matrix(read.delim(file.path(base_dir, 'data/CRISPR.txt'), header = FALSE))
genes_index <- read.delim(file.path(base_dir, 'data/genes_index.txt'), header = FALSE)
cell_index <- read.delim(file.path(base_dir, 'data/cell_index.txt'),  header = FALSE)
dimnames(CRISPR) <- list(cell_index$V1, genes_index$V1)

isEssential <- CRISPR <= ess_cutoff

# Lineage (tissue of origin) of each cell line, in the same order as CRISPR
cell_lines_data <- read_excel(file.path(base_dir, 'data/cell_lines.xlsx'))
lineage <- cell_lines_data$OncotreeLineage[match(cell_index$V1, cell_lines_data$ModelID)]

# Lineages with very few cell lines give unreliable means: group them into 'Other'
small_lineages <- names(which(table(lineage) < min_lineage))
lineage[lineage %in% small_lineages] <- 'Other'
lineage <- factor(lineage)


########## 2. gMCS-Net predictions ##########

# Each cell line is in the test set of exactly one fold, so the 5 test sets together
# give one prediction for every (cell line, gene) pair.
gMCS_Net_pred <- CRISPR * NA # empty matrix with the same layout as CRISPR
fold_of_cell  <- setNames(rep(NA, nrow(CRISPR)), rownames(CRISPR))

for (f in 1:5) {
  fold_data <- read.table(file.path(base_dir, sprintf('data/fold_%d_data.txt', f)),
                          header = TRUE, sep = '\t', stringsAsFactors = FALSE)
  test <- subset(fold_data, group == 'Test')
  test$pred <- read.table(file.path(pred_dir, sprintf('test_predictions_delta_fold%d_seed0.txt', f)))[[1]]
  test <- subset(test, gene != 'no_gene')

  # Place each prediction in its row (cell line) and column (gene), matching by name
  gMCS_Net_pred[cbind(match(test$cell_line, rownames(CRISPR)),
                      match(test$gene, colnames(CRISPR)))] <- test$pred
  fold_of_cell[unique(test$cell_line)] <- f
}


########## 3. XGBoost predictions ##########

# In the .rds file rows are genes and columns are cell lines: transpose it
XGB_pred <- t(readRDS(xgb_file))
dimnames(XGB_pred) <- dimnames(CRISPR) # same order as CRISPR (cell_index x genes_index)
stopifnot(!anyNA(XGB_pred))


########## 4. Baseline models (no expression) ##########

# In each fold the means are computed ONLY with the cell lines that are not in the test set,
# as a real model that has never seen the test cell lines.
GeneMean_pred <- CRISPR * NA
GeneMeanLin_pred <- CRISPR * NA

for (f in 1:5) {
  is_test  <- fold_of_cell == f
  is_train <- !is_test

  # GeneMean: the same prediction for every test cell line = mean of the gene in training
  gene_means <- colMeans(CRISPR[is_train, ])
  GeneMean_pred[is_test, ] <- matrix(gene_means, nrow = sum(is_test), ncol = ncol(CRISPR), byrow = TRUE)

  # GeneMean+Lineage: mean of the gene in the training cell lines of the SAME lineage
  for (l in levels(lineage)) {
    test_l <- is_test  & lineage == l
    train_l <- is_train & lineage == l
    if (!any(test_l)) next
    if (sum(train_l) >= 3) {
      GeneMeanLin_pred[test_l, ] <- matrix(colMeans(CRISPR[train_l, , drop = FALSE]),
                                           nrow = sum(test_l), ncol = ncol(CRISPR), byrow = TRUE)
    } else {                                        # fewer than 3 training lines of this lineage: use the gene mean
      GeneMeanLin_pred[test_l, ] <- GeneMean_pred[test_l, ]
    }
  }
}

models <- list('gMCS-Net' = gMCS_Net_pred,
               'XGBoost' = XGB_pred,
               'GeneMean' = GeneMean_pred,
               'GeneMean+Lineage' = GeneMeanLin_pred)


########## 5. Table 1: global metrics ##########

# ----------------------------------------
# global_metrics
# ----------------------------------------
# Global performance of a prediction matrix over all (cell line, gene) pairs.
# The PPV is computed at the cutoff that gives the same recall (target_recall) for every model.
#
# Args:
#   pred: numeric matrix [cell lines x genes] aligned with CRISPR (more negative = more essential)
#
# Returns:
#   One-row data.frame with Pearson, Spearman, AUROC, AUPRC, the cutoff and the PPV at that cutoff.

global_metrics <- function(pred) {
  # Cutoff that gives a recall of target_recall for this model
  cutoff <- sort(pred[isEssential])[ceiling(target_recall * sum(isEssential))]
  predicted_essential <- pred <= cutoff
  TP <- sum(predicted_essential & isEssential)
  FP <- sum(predicted_essential & !isEssential)

  roc_obj <- prediction(-as.vector(pred), as.vector(isEssential)) # minus sign: more negative = more essential
  data.frame(Pearson = cor(as.vector(CRISPR), as.vector(pred)),
             Spearman = cor(as.vector(CRISPR), as.vector(pred), method = 'spearman'),
             AUROC = performance(roc_obj, 'auc')@y.values[[1]],
             AUPRC = performance(roc_obj, 'aucpr')@y.values[[1]],
             cutoff = cutoff,
             PPV = TP / (TP + FP))
}

table1 <- do.call(rbind, lapply(names(models), function(m) data.frame(model = m, global_metrics(models[[m]]))))
#write.csv(table1, file.path(out_dir, 'table1_global_metrics.csv'), row.names = FALSE)


########## 6. Decomposition into general, lineage and within-lineage parts ##########

# ----------------------------------------
# decompose
# ----------------------------------------
# Split an essentiality (or prediction) matrix into its three additive parts.
#
# Args:
#   M: numeric matrix [cell lines x genes]; uses the global factor `lineage`
#
# Returns:
#   List with
#     general: mean of each gene (one value per gene)
#     lineage: deviation of the lineage mean from the gene mean [cell lines x genes]
#     within: deviation of each cell line from its lineage mean [cell lines x genes]
decompose <- function(M) {
  general  <- colMeans(M)
  lin_mean <- apply(M, 2, function(y) ave(y, lineage, FUN = mean)) # gene mean within the lineage of each cell line
  list(general = general,
       lineage = sweep(lin_mean, 2, general),
       within  = M - lin_mean)
}

dec_DepMap <- decompose(CRISPR)


########## 7. Table 2: share of DepMap variance in each part ##########

# The three parts are orthogonal, so their sums of squares add up to the total sum of squares
total_var <- sum((CRISPR - mean(CRISPR))^2)
table2 <- data.frame(
  component = c('General (gene mean)', 'Lineage-dependent', 'Within-lineage'),
  percent_of_variance = 100 * c(nrow(CRISPR) * sum((dec_DepMap$general - mean(CRISPR))^2),
                                sum(dec_DepMap$lineage^2),
                                sum(dec_DepMap$within^2)) / total_var)

#write.csv(table2, file.path(out_dir, 'table2_variance_DepMap.csv'), row.names = FALSE)


########## 8. Gene classes ##########

# Based on the fraction of cell lines in which each gene is essential in DepMap
frac_essential <- colMeans(isEssential)
gene_class <- ifelse(frac_essential >= 0.9, 'Common essential',
              ifelse(frac_essential <  0.1, 'Non-essential', 'Selective'))
gene_class <- factor(gene_class, levels = c('Common essential', 'Selective', 'Non-essential'))


########## 9. Table 3: correlation and spread of each part ##########

# Heteroscedasticity: the most essential genes vary more across cell lines (they are noisier).
# To prevent them from dominating the pooled correlations, each gene is divided by its standard
# deviation in DepMap before pooling all genes.
sd_DepMap <- apply(CRISPR, 2, sd)
scale_by_gene <- function(M) sweep(M, 2, sd_DepMap, '/')

# ----------------------------------------
# component_metrics
# ----------------------------------------
# Agreement between a prediction matrix and DepMap in each part of the decomposition, and the
# spread of each part, for a subset of genes.
#
# Args:
#   pred: numeric matrix [cell lines x genes] aligned with CRISPR
#   genes: logical vector selecting the genes (columns) to evaluate
#
# Returns:
#   One-row data.frame with the number of genes, the correlation with DepMap of the general,
#   lineage and within-lineage parts, the median per-gene correlation across cell lines, and the
#   SD of each part (general: SD across genes; lineage/within: median over genes of the SD across
#   cell lines).
component_metrics <- function(pred, genes) {
  dec <- decompose(pred)
  pooled_cor <- function(obs, prd) cor(as.vector(scale_by_gene(obs)[, genes]),
                                       as.vector(scale_by_gene(prd)[, genes]))
  per_gene_r <- sapply(which(genes), function(j) suppressWarnings(cor(CRISPR[, j], pred[, j])))

  data.frame(n_genes = sum(genes),
             # Agreement: correlation between prediction and DepMap in each part
             r_general = cor(dec_DepMap$general[genes], dec$general[genes]), # which genes are essential?
             r_lineage = pooled_cor(dec_DepMap$lineage, dec$lineage), # in which lineages?
             r_within_lineage = pooled_cor(dec_DepMap$within,  dec$within), # which cell lines within a lineage?
             median_r_per_gene = median(per_gene_r, na.rm = TRUE), # correlation across cell lines, gene by gene
             # Spread: how much each part varies (compare with the DepMap row)
             SD_general = sd(dec$general[genes]),
             SD_lineage = median(apply(dec$lineage[, genes, drop = FALSE], 2, sd)),
             SD_within_lineage = median(apply(dec$within[,  genes, drop = FALSE], 2, sd)))
}

# Only the models that use expression, plus DepMap as the reference for the spread.
# The baselines are not included: by construction they have no within-lineage variation,
# so their correlations for that part are meaningless.
models_and_DepMap <- c(list(DepMap = CRISPR), models[c('gMCS-Net', 'XGBoost')])
gene_groups <- c(list('All genes' = rep(TRUE, ncol(CRISPR))),
                 lapply(setNames(levels(gene_class), levels(gene_class)), function(k) gene_class == k))

table3 <- do.call(rbind, lapply(names(gene_groups), function(g)
  do.call(rbind, lapply(names(models_and_DepMap), function(m)
    data.frame(gene_group = g, model = m, component_metrics(models_and_DepMap[[m]], gene_groups[[g]]))))))

#write.csv(table3, file.path(out_dir, 'table3_components.csv'), row.names = FALSE)


########## 10. Summary figure ##########

# Correlations of gMCS-Net and XGBoost with DepMap by part and gene class
plot_data <- subset(table3, model != 'DepMap')
plot_data <- data.frame(gene_group = rep(plot_data$gene_group, 3),
                        model = rep(plot_data$model, 3),
                        component = rep(c('General', 'Lineage-dependent', 'Within-lineage'), each = nrow(plot_data)),
                        r = c(plot_data$r_general, plot_data$r_lineage, plot_data$r_within_lineage))
plot_data$gene_group <- factor(plot_data$gene_group, levels = names(gene_groups))

#ggplot(plot_data) + aes(x = component, y = r, fill = model) +
#  geom_col(position = 'dodge', width = 0.7) +
#  facet_wrap(~ gene_group, nrow = 1) +
#  theme_minimal(base_size = 13) +
#  theme(axis.text.x = element_text(angle = 30, hjust = 1), legend.position = 'top',
#        panel.grid.minor = element_blank()) +
#  scale_fill_manual(values = c('gMCS-Net' = '#2E507B', 'XGBoost' = '#6E9D80')) +
#  scale_y_continuous(limits = c(0, 1)) +
#  labs(x = NULL, y = 'Correlation with DepMap', fill = NULL)

#ggsave(file.path(out_dir, 'fig_components.pdf'), p, width = 12, height = 4.5)



########## 11. Table 4: cell-line-specific (selective) signal ##########

#### (a) Interaction correlation ####
# The mean of each gene and the mean of each cell line are removed from both matrices (DepMap and
# prediction) and the residuals are correlated. It measures whether the model identifies which
# cell lines are more (or less) dependent on a gene than expected from the gene and the cell line alone.
double_center <- function(M) {
  M <- sweep(M, 2, colMeans(M))   # remove the mean of each gene
  sweep(M, 1, rowMeans(M))        # remove the mean of each cell line
}
interaction_r <- function(pred) cor(as.vector(double_center(CRISPR)), as.vector(double_center(pred)))

#### (b) Partial correlation given the lineage (selective genes only) ####
# For each gene, correlation across cell lines between DepMap and the prediction after regressing
# out the GeneMean+Lineage prediction from both. A value > 0 means that the model carries
# information about the individual cell line beyond its lineage.
partial_r <- function(pred) {
  sapply(which(gene_class == 'Selective'), function(j) {
    lin <- GeneMeanLin_pred[, j]
    cor(resid(lm(CRISPR[, j] ~ lin)), resid(lm(pred[, j] ~ lin)))
  })
}

table4 <- do.call(rbind, lapply(names(models), function(m) {
  pr <- if (m %in% c('gMCS-Net', 'XGBoost')) partial_r(models[[m]]) else NA   # not meaningful for the baselines
  data.frame(model = m,
             interaction_r = interaction_r(models[[m]]),
             partial_r_selective_median = median(pr),
             partial_r_selective_pct_positive = 100 * mean(pr > 0))
}))
print(table4, digits = 3)
write.csv(table4, file.path(out_dir, 'table4_selective_signal.csv'), row.names = FALSE)
