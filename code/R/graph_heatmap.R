
# ==============================================================================
# Essentiality heatmaps: DepMap vs gMCS-Net and DepMap vs XGBoost
# ==============================================================================
#
# Draws the experimental (DepMap CRISPR) essentiality matrix [genes x cell lines] stacked above the
# essentiality predicted in 5-fold cross-validation by gMCS-Net (final configuration 'sd5', test
# 'delta' predictions) and, in a second figure, by the XGBoost baseline (trained here with the same
# procedure and folds as in metrics.R).
# Cell lines (columns) are ordered by lineage and genes (rows) by their mean DepMap essentiality;
# values are clipped to [-2.5, 0.5] for display.
#
# Inputs: CRISPR.txt, Expression.txt, genes_index.txt, cell_index.txt, cell_lines.xlsx,
#   fold_<k>_data.txt and the gMCS-Net test predictions.
# Outputs: two heatmaps drawn on the active graphics device (DepMap + gMCS-Net, DepMap + XGBoost).
# ==============================================================================

########## Libraries ##########

library(readxl)
library(dplyr)
library(tidyr)
library(tibble)
library(ComplexHeatmap)
library(circlize)
library(grid)
library(scales)
library(RColorBrewer)
library(xgboost)
library(preprocessCore)


########## Data ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
CRISPR <- read.delim('./data/CRISPR.txt', header = FALSE)
Expression <- read.delim('./data/Expression.txt',   header = FALSE)

genes_index <- read.delim('./data/genes_index.txt', header = FALSE)
cell_index <- read.delim('./data/cell_index.txt', header = FALSE)
cell_lines_data <- read_excel('./data/cell_lines.xlsx')


########## gMCS-Net cross-validation results ##########

# Test rows of the 5 folds (each cell line is tested in exactly one fold)
test_rows_all <- lapply(1:5, function(i) {
  file_path <- sprintf('./data/fold_%d_data.txt', i)
  df <- read.table(file_path, header = TRUE, sep = '\t', stringsAsFactors = FALSE)
  subset(df, group == 'Test')
})

test_data <- do.call(rbind, test_rows_all)
test_data <- test_data[,-4]

test_predictions <- unlist(lapply(1:5, function(i) {
  file_path <- sprintf('./results/cross-validation/sd5/test_predictions_delta_fold%d_seed0.txt', i)
  df <- read.table(file_path, header = FALSE, sep = '\t', stringsAsFactors = FALSE)
  df[[1]]
}))

# Predictions are written in the same order as the test rows
test_data$pred <- test_predictions
test_data <- data.frame(test_data, row.names = NULL)

# Drop the wild-type control rows (no knockout)
gMCS_Net_results <- test_data[-which(test_data$gene == 'no_gene'),]


########## XGBoost ##########

# Same folds as gMCS-Net: set.seed(123); sample(1:5, 1103, TRUE)
set.seed(123)

# Genes x cell lines; expression is quantile-normalised across cell lines
CRISPR_xgboost <- t(as.matrix(CRISPR))
Expression_xgboost <- t(as.matrix(Expression))
Expression_xgboost <- normalize.quantiles(Expression_xgboost)

# Add a wild-type control row (no knockout, essentiality 0)
CRISPR_all <- rbind(CRISPR_xgboost, rep(0, ncol(CRISPR_xgboost)))
Expression_all <- rbind(Expression_xgboost, rep(0, ncol(Expression_xgboost)))
XGBoost_pred <- CRISPR_all * 0

k <- 5
sets <- sample(1:k, 1103, replace = TRUE)

for (trial in 1:k) {
  cat('fold:', trial, '\n')
  test  <- sets == trial
  train <- sets != trial
  
  # ----- TRAIN -----
  # One sample per (gene, cell line): the cell line's expression profile with the knocked-out
  # gene shifted by -5 (no shift for the wild-type control row)
  viability <- as.vector(CRISPR_all[, train])
  Expression_trial <- Expression_all[, train]
  
  Big_Expression <- kronecker(Expression_trial,
                              matrix(1, ncol = nrow(Expression_trial), nrow = 1))
  KO <- diag(rep(-5, nrow(Expression_trial)))
  KO[nrow(Expression_trial), nrow(Expression_trial)] <- 0
  Big_KO <- kronecker(matrix(1, ncol = ncol(Expression_trial), nrow = 1), KO)
  Big_ExpressionKO <- Big_Expression + Big_KO
  rownames(Big_ExpressionKO) <- rownames(CRISPR_all)
  
  dtrain <- xgb.DMatrix(t(Big_ExpressionKO), label = viability, nthread = 2)
  
  # ----- TEST -----
  viability <- as.vector(CRISPR_all[, test])
  Expression_trial <- Expression_all[, test]
  
  Big_Expression <- kronecker(Expression_trial,
                              matrix(1, ncol = nrow(Expression_trial), nrow = 1))
  KO <- diag(rep(-5, nrow(Expression_trial)))
  KO[nrow(Expression_trial), nrow(Expression_trial)] <- 0
  Big_KO <- kronecker(matrix(1, ncol = ncol(Expression_trial), nrow = 1), KO)
  Big_ExpressionKO <- Big_Expression + Big_KO
  
  dtest <- xgb.DMatrix(t(Big_ExpressionKO), label = viability, nthread = 2)
  
  # Train on the training cell lines and predict the test cell lines
  param <- list(verbosity = 2, device = 'cuda',
                objective = 'reg:squarederror',
                lambda = 0, alpha = 0, eta = 0.4)
  bst <- xgb.train(param, dtrain, nrounds = 1000,
                   watchlist = list(train = dtrain, eval = dtest))
  
  XGBoost_pred[, test] <- matrix(predict(bst, dtest), nrow = nrow(CRISPR_all))
}

# Delta predictions: subtract the wild-type (no_gene) prediction of each cell line, then drop that row
XGBoost_pred_nogene <- XGBoost_pred - matrix(XGBoost_pred[nrow(XGBoost_pred), ],
         nrow = nrow(XGBoost_pred), ncol = ncol(XGBoost_pred), byrow = TRUE)

XGBoost_pred_nogene <- XGBoost_pred_nogene[-nrow(XGBoost_pred_nogene), ]

# Assign dimension names
rownames(XGBoost_pred_nogene) <- genes_index$V1
colnames(XGBoost_pred_nogene) <- cell_index$V1


########## Data preparation ##########

# Align metadata with cell_index and rename id
cell_lines_data <- cell_lines_data[match(cell_index$V1, cell_lines_data$ModelID),]
colnames(cell_lines_data)[1] <- 'cell_line'

# Join predictions/labels with metadata
gMCS_Net_results <- gMCS_Net_results %>%
  left_join(cell_lines_data, by = 'cell_line')

# Build gene x cell line matrices (DepMap essentiality / gMCS-Net predictions)
data_DepMap <- gMCS_Net_results[,c('cell_line', 'gene', 'essentiality')] 
matrix_DepMap <- data_DepMap %>%
  pivot_wider(names_from = cell_line, values_from = essentiality) %>%
  column_to_rownames(var = 'gene')

data_gMCS_Net <- gMCS_Net_results[,c('cell_line', 'gene', 'pred')] 
matrix_gMCS_Net <- data_gMCS_Net %>%
  pivot_wider(names_from = cell_line, values_from = pred) %>%
  column_to_rownames(var = 'gene')

# Genes and cell lines shared with the gMCS-Net matrices, used to align XGBoost
common_genes <- intersect(rownames(matrix_DepMap), rownames(XGBoost_pred_nogene))
common_cells <- intersect(colnames(matrix_DepMap), colnames(XGBoost_pred_nogene))

# Convert to matrix
matrix_DepMap <- as.matrix(matrix_DepMap)
matrix_gMCS_Net <- as.matrix(matrix_gMCS_Net)
matrix_XGB <- XGBoost_pred_nogene[common_genes, common_cells]

# Order cell lines by lineage
lineage_order <- cell_lines_data %>%
  filter(cell_line %in% colnames(matrix_DepMap)) %>%
  arrange(OncotreeLineage) %>%
  pull(cell_line)

matrix_DepMap <- matrix_DepMap[, lineage_order]
matrix_gMCS_Net <- matrix_gMCS_Net[, lineage_order]
matrix_XGB <- matrix_XGB[, lineage_order]

# Clip values to [-2.5, 0.5] for visualisation
clip <- function(m) apply(m, c(1, 2), squish, range = c(-2.5, 0.5))
matrix_DepMap_plot <- clip(matrix_DepMap)
matrix_gMCS_Net_plot <- clip(matrix_gMCS_Net)
matrix_XGB_plot <- clip(matrix_XGB)

# Order genes by experimental essentiality mean (descending)
row_means <- rowMeans(matrix_DepMap, na.rm = TRUE)
row_order_mean <- order(row_means, decreasing = TRUE)

matrix_DepMap_ordered <- matrix_DepMap_plot[row_order_mean, ]
matrix_gMCS_Net_ordered <- matrix_gMCS_Net_plot[row_order_mean, ]
matrix_XGB_ordered <- matrix_XGB_plot[row_order_mean, ]


########## Heatmaps ##########

#### Colours ####
ColRamp <- c('#0a2239', '#1e3d59', '#3a7ca5', '#82aee0', '#e0f7fa', '#f4a261')

col_fun <- circlize::colorRamp2(seq(-2.5, 0.5, length.out = length(ColRamp)), ColRamp)

#### Shared horizontal legend ####
lg_title_gp <- gpar(fontsize = 18, fontface = 'bold')
lg_labels_gp <- gpar(fontsize = 16)

lgd_ess <- Legend(title = 'Essentiality',
                  col_fun = col_fun,
                  direction = 'horizontal',
                  legend_width = unit(140, 'mm'),
                  grid_height = unit(5, 'mm'),
                  title_gp = lg_title_gp,
                  labels_gp = lg_labels_gp)

lgd_pack <- packLegend(lgd_ess, direction = 'horizontal', gap = unit(10, 'mm'))


########## Heatmap: DepMap + gMCS-Net ##########

ht_DepMap <- Heatmap(matrix_DepMap_ordered,
                     name = 'Essentiality',
                     col = col_fun,
                     show_row_names = FALSE,
                     show_column_names = FALSE,
                     cluster_rows = FALSE,
                     cluster_columns = FALSE,
                     row_title = 'DepMap',
                     row_title_gp = gpar(fontsize = 24),
                     show_heatmap_legend = FALSE)

ht_gMCS_Net <- Heatmap(matrix_gMCS_Net_ordered,
                       name = 'Essentiality',
                       col = col_fun,
                       show_row_names = FALSE,
                       show_column_names = FALSE,
                       cluster_rows = FALSE,
                       cluster_columns = FALSE,
                       row_title = 'gMCS-Net',
                       row_title_gp = gpar(fontsize = 24),
                       show_heatmap_legend = FALSE)

ht1_list <- ht_DepMap %v% ht_gMCS_Net

draw(ht1_list,
     merge_legend = FALSE,
     gap = unit(3, 'mm'),
     legend_grouping = 'adjusted',
     heatmap_legend_side = 'bottom',
     annotation_legend_side = 'right',
     heatmap_legend_list = list(lgd_pack))


########## Heatmap: DepMap + XGBoost ##########

ht_XGBoost <- Heatmap(matrix_XGB_ordered,
                      name = 'Essentiality', 
                      col = col_fun,
                      show_row_names = FALSE, 
                      show_column_names = FALSE,
                      cluster_rows = FALSE, 
                      cluster_columns = FALSE,
                      row_title = 'XGBoost', 
                      row_title_gp = gpar(fontsize = 24),
                      show_heatmap_legend = FALSE)

ht2_list <- ht_DepMap %v% ht_XGBoost

draw(ht2_list,
     merge_legend = FALSE,
     gap = unit(3, 'mm'),
     legend_grouping = 'adjusted',
     heatmap_legend_side = 'bottom',
     annotation_legend_side = 'right',
     heatmap_legend_list = list(lgd_pack))


