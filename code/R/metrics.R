# ==============================================================================
# Performance of gMCS-Net, the fixed-threshold method and XGBoost
# ==============================================================================
#
# Compares the essentiality predictions of three methods against DepMap CRISPR
# scores (essential if score <= -0.6) for 386 genes and 1,103 cell lines:
#   - gMCS-Net: out-of-fold predictions of the 5-fold cross-validation (sd5).
#   - Fixed-threshold method: a gene is predicted essential if it is the only
#     expressed gene of a gMCS, using several expression quantiles as threshold
#     (thMatrix and predictEssentiality in AuxFunctions.R).
#   - XGBoost: trained on the same knockout representation (expression - 5 for
#     the knocked-out gene) with the same 5-fold split by cell line.
#
# Outputs: classification metrics, Pearson and Spearman correlations, bar plot
# of the metrics, ROC and precision-recall curves, AUROC and AUPRC, and the
# XGBoost predictions (results/XGBoost/XGBoost_predictions.rds).
# ==============================================================================


########## Libraries ##########

library(readr)
library(readxl)
library(Matrix)
library(ggplot2)
library(mltools)
library(tidyverse)
library(glmnet)
library(preprocessCore)
library(xgboost)
library(ROCR)


########## Load functions ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
Rcpp::sourceCpp('./code/R/max_col_sparse.cpp')
source('./code/R/AuxFunctions.R')


########## Data ##########

gMCSs <- read.table('./data/gMCSs.txt', header = TRUE)
CRISPR <- read.delim('./data/CRISPR.txt', header = FALSE)
Expression <- read.delim('./data/Expression.txt', header=FALSE)

genes_index <- read.delim('./data/genes_index.txt', header = FALSE)
cell_index <- read.delim('./data/cell_index.txt', header = FALSE)
cell_lines_data <- read_excel('./data/cell_lines.xlsx')


########## gMCS-Net ##########

#### Results ####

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

test_data$pred <- test_predictions
test_data <- data.frame(test_data, row.names = NULL)

gMCS_Net_results <- test_data[-which(test_data$gene == 'no_gene'),]


#### Metrics ####

pear_gMCSNet <- cor(gMCS_Net_results$essentiality, gMCS_Net_results$pred)
spear_gMCSNet <- cor(gMCS_Net_results$essentiality, gMCS_Net_results$pred, method = 'spearman')

get_metrics(table(gMCS_Net_results$essentiality <= -0.6, gMCS_Net_results$pred < -0.682))


########## Fixed-threshold method ##########

CRISPR <- as.data.frame(CRISPR)
genes_index <- as.data.frame(genes_index)
cell_index <- as.data.frame(cell_index)
gMCSs <- as.data.frame(gMCSs)
Expression <- as.data.frame(Expression)

rownames(genes_index) <- genes_index[,1]
colnames(CRISPR) <- as.vector(genes_index[,2])
rownames(CRISPR) <- as.vector(cell_index[,1])

colnames(Expression) <- as.vector(genes_index[,2])
rownames(Expression) <- as.vector(cell_index[,1])

CRISPR_matrix <- as.matrix(CRISPR)
gMCSs_matrix <- Matrix(as.matrix(gMCSs))
Expression_matrix <- as.matrix(Expression)

# Evaluate across several expression quantile thresholds
probs <- c(0.0001, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.98)
FoM <- data.frame(Probability = numeric(),
                  PPV = numeric(),
                  FDR = numeric(),
                  TPR = numeric(),
                  FNR = numeric(),
                  TNR = numeric(),
                  NPV = numeric(),
                  FPR = numeric(),
                  F1_Score = numeric(),
                  Accuracy = numeric(),
                  MCC = numeric())

for(prob in probs) {
  th_matrix <- thMatrix(Expression_matrix, gMCSs_matrix, prob = prob)
  isExpressed <- Expression_matrix >= (th_matrix-1e-8)
  
  predictedEssential <- predictEssentiality(isExpressed, gMCSs_matrix)
  isEssential <- CRISPR <= -0.6
  
  metrics <- get_metrics(table(isEssential, predictedEssential))
  FoM <- rbind(FoM, data.frame(prob, metrics))
  print(paste('Metrics for probability', prob))
  print(metrics)
}

th_matrix <- thMatrix(Expression_matrix, gMCSs_matrix, prob = 0.02)
fixed_pred <- predictEssentiality(Expression_matrix >= (th_matrix - 1e-8), gMCSs_matrix)

pear_fixed <- cor(as.vector(CRISPR_matrix), -as.numeric(fixed_pred))
spear_fixed <- cor(as.vector(CRISPR_matrix), -as.numeric(fixed_pred), method = 'spearman')


########## XGBoost ##########

set.seed(123)

CRISPR_xgboost <- t(as.matrix(CRISPR))
Expression_xgboost <- t(as.matrix(Expression))
Expression_xgboost <- normalize.quantiles(Expression_xgboost)

# Build matrices with wild type control
CRISPR_all <- rbind(CRISPR_xgboost, rep(0, ncol(CRISPR_xgboost))) # Add wild type samples
XGBoost_pred <- CRISPR_all * 0

Expression_all <- rbind(Expression_xgboost, rep(0, ncol(Expression_xgboost)))

# 5-fold cross-validation over 1103 cell lines
k <- 5
sets <- sample(1:k, 1103, replace=TRUE)

for (trial in 1:k) {
  cat('fold: ', trial, '\n')
  test <- sets == trial
  train <- sets != trial
  
  # ----- Build expanded TRAIN expression matrix ----
  viability <- as.vector(CRISPR_all[,train])
  Expression_trial <- Expression_all[,train]
  
  # Repeat each expression profile across all KO genes (kronecker product)
  Big_Expression <- kronecker(Expression_trial, 
                              matrix(1, ncol = nrow(Expression_trial), nrow = 1)) 
  
  # KO mask: -5 for KO, 0 for 'no_gene'
  KO <- diag(rep(-5, nrow(Expression_trial)))
  KO[nrow(Expression_trial), nrow(Expression_trial)] <- 0 # No_gene KO does not affect expression
  
  Big_KO <- kronecker(matrix(1, ncol = ncol(Expression_trial), nrow = 1), KO) 
  Big_ExpressionKO <- Big_Expression + Big_KO
  rownames(Big_ExpressionKO) <- rownames(CRISPR_all)
  
  dtrain <- with(list(data = t(Big_ExpressionKO), label = viability), 
                 xgb.DMatrix(data, label = label, nthread = 2))
  
  # ----- Build expanded TEST expression matrix -----
  viability <- as.vector(CRISPR_all[,test])
  Expression_trial <- Expression_all[,test]
  
  Big_Expression <- kronecker(Expression_trial, 
                              matrix(1, ncol = nrow(Expression_trial), nrow = 1)) 
  KO <- diag(rep(-5, nrow(Expression_trial)))
  KO[nrow(Expression_trial), nrow(Expression_trial)] <- 0 # no_gene KO has no effect
  Big_KO <- kronecker(matrix(1, ncol = ncol(Expression_trial), nrow = 1), KO) 
  Big_ExpressionKO <- Big_Expression + Big_KO
  
  dtest <- with(list(data = t(Big_ExpressionKO), label = viability), 
                xgb.DMatrix(data, label = label, nthread = 2))
  
  watchlist <- list(train = dtrain, eval = dtest)
  
  # XGBoost hyperparameters (using GPU if available via device='cuda')
  param <- list(verbosity = 2, device = 'cuda', objective = 'reg:squarederror', lambda = 0, alpha = 0, eta = 0.4)
  bst <- xgb.train(param, dtrain, nrounds = 1000, watchlist)
  
  # Predict on the test fold and place results in the original shape
  salida <- predict(bst, dtest)
  XGBoost_pred[,test] <- salida
}


# Delta recalibration: Drop the wild-type (no_gene) prediction
CRISPR_all <- CRISPR_all[-nrow(CRISPR_all),]
Expression_all <- Expression_all[-nrow(Expression_all),]
XGBoost_pred_nogene <- XGBoost_pred - 
  matrix(XGBoost_pred[nrow(XGBoost_pred),], nrow = nrow(XGBoost_pred), ncol = ncol(XGBoost_pred), byrow = T)
XGBoost_pred_nogene <- XGBoost_pred_nogene[-nrow(XGBoost_pred_nogene),]

saveRDS(XGBoost_pred_nogene, './results/XGBoost/XGBoost_predictions.rds')


#### Metrics ####

pear_xgboost <- cor(as.vector(XGBoost_pred_nogene), as.vector(CRISPR_xgboost))
spear_xgboost <- cor(as.vector(XGBoost_pred_nogene), as.vector(CRISPR_xgboost), method = 'spearman')

isEssential <- CRISPR <= -0.6
get_metrics(table(isEssential, t(XGBoost_pred_nogene) < -0.554))


#### False negatives gMCS-Net and XGBoost ####

# Match gMCS-Net to XGBoost cell lines order

gMCS_Net_pred <- matrix(NA_real_, nrow = nrow(cell_index), ncol = nrow(genes_index))
gMCS_Net_pred[cbind(match(gMCS_Net_results$cell_line, cell_index[, 1]),
                    match(gMCS_Net_results$gene, genes_index[, 1]))] <- gMCS_Net_results$pred

table(gMCS_Net = gMCS_Net_pred[isEssential] < -0.682, XGBoost  = t(XGBoost_pred_nogene)[isEssential] < -0.554)


########## Graph metrics ##########

# Compute and extract metrics 
m_gMCS_Net <- get_metrics(table(gMCS_Net_results$essentiality <= -0.6, gMCS_Net_results$pred <= -0.682))
m_fixed <- FoM[3,-1]
m_XGBoost <- get_metrics(table(isEssential, t(XGBoost_pred_nogene) < -0.554))

metrics <- data.frame(rbind(m_gMCS_Net, m_fixed, m_XGBoost))

# Add Pearson and Spearman correlations #
metrics$pearson <- c(round(pear_gMCSNet, 3), 
                     round(pear_fixed, 3),
                     round(pear_xgboost, 3))

metrics$spearman <- c(round(spear_gMCSNet, 3), 
                      round(spear_fixed, 3),
                      round(spear_xgboost, 3))

cols_to_keep <- c('PPV', 'TNR', 'F1_Score', 'FDR', 'Accuracy', 'MCC', 'pearson', 'spearman')
metrics <- metrics[, cols_to_keep]
colnames(metrics) <- c('ppv', 'specificity', 'f1', 'fdr', 'accuracy', 'mcc', 'pearson', 'spearman')

# Add method labels corresponding to each row of the metrics table
metrics$method <- c('gMCS-Net (-0.682 cutoff)', 'Fixed-threshold (2% expression cutoff)', 'XGBoost (-0.554 cutoff)')

# Reshape the data frame into long format for plotting with ggplot2
metrics_plot <- metrics %>%
  pivot_longer(cols = -method,
               names_to = 'metric',
               values_to = 'Score')

# Ensure method factor order for plotting
metrics_plot$method <- factor(metrics_plot$method, levels = c('gMCS-Net (-0.682 cutoff)', 
                                                              'Fixed-threshold (2% expression cutoff)', 
                                                              'XGBoost (-0.554 cutoff)'))

# Order metrics for consistent x-axis representation
metrics_plot$metric <- factor(metrics_plot$metric,
                              levels = c('pearson', 'spearman', 'mcc', 'ppv','specificity', 'f1', 'fdr', 'accuracy'))

# Create spacing between metric categories on the x-axis
gap_factor <- 2 
metrics_plot$metric_pos <- as.numeric(metrics_plot$metric) * gap_factor

# Create a grouped bar plot comparing metrics across methods
ggplot(metrics_plot) + aes(x = metric_pos, y = Score, fill = method) +
  geom_bar(stat = 'identity', position = 'dodge', color = NA, width = 1.2) +
  theme_minimal() +
  guides(fill = guide_legend(direction = 'horizontal', nrow = 1, byrow = TRUE)) +
  theme(legend.position = 'top',
        legend.title = element_blank(),
        legend.text = element_text(size = rel(1.5), margin = margin(l = 10, r = 30)),  
        legend.key.width = unit(1.2, 'cm'),
        legend.key = element_rect(fill = 'transparent', colour = NA),
        plot.title = element_blank(),
        axis.text.x = element_text(hjust = 0.5, vjust = 1, margin = margin(6, 0, 6, 0), size = rel(2.5), colour = 'black'),
        axis.text.y = element_text(margin = margin(0, 6, 0, 6), size = rel(2.5), colour = 'black'), 
        axis.title.x = element_blank(),
        axis.title.y = element_text(hjust = 0.5, margin = margin(0, 4, 0, 0), size = rel(2.2)),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.background = element_rect(fill = 'white', colour = 'black', linewidth = 1),
        plot.background = element_rect(fill = 'white', colour = NA),
        axis.ticks = element_line(color = 'black', linewidth = 1),
        axis.ticks.length = unit(0.25, 'cm')) +
  scale_fill_manual(values = c('#2E507B', '#FEDC97', '#6E9D80')) +
  scale_x_continuous(breaks = sort(unique(metrics_plot$metric_pos)),
                     labels = c('Pearson', 'Spearman', 'MCC', 'PPV','Specificity', 'F1', 'FDR', 'Accuracy')) +
  scale_y_continuous(breaks = seq(0, 1, by = 0.25), limits = c(0, 1), expand = expansion(mult = c(0, 0.01)))


########## ROC curves ##########

#### gMCS-Net ####

pred_gmcs <- prediction(-as.vector(gMCS_Net_pred), as.vector(isEssential))
perf_gmcs_roc <- performance(pred_gmcs, 'tpr', 'fpr')

####  XGBoost #### 

pred_xgb <- prediction(-as.vector(t(XGBoost_pred_nogene)), as.vector(isEssential))
perf_xgb_roc <- performance(pred_xgb, 'tpr', 'fpr')

#### ROC curves #### 
par(mar = c(5, 5, 3, 1) + 0.1,
    cex.axis = 1.6,
    cex.lab = 1.8,
    cex.main = 1.8)

# gMCS-Net 
plot(perf_gmcs_roc,
     main = 'ROC Curve',
     xlab = 'False Positive Rate',
     ylab = 'True Positive Rate',
     col = '#2E507B',
     lwd = 4)

# Fixed-method
lines(FoM$FPR, FoM$TPR, lwd = 3, col = '#FEDC97')
points(FoM$FPR, FoM$TPR, pch = 16, col = '#98845a', cex = 1)
points(FoM$FPR[3], FoM$TPR[3], pch = 16, col = '#cb8778', cex = 2)

# XGBoost
plot(perf_xgb_roc, add = TRUE, col = '#6E9D80', lwd = 4)


########## PR gMCS-Net ########## 
perf_gmcs_pr <- performance(pred_gmcs, 'prec', 'rec')

####  PR XGBoost#### 
perf_xgb_pr <- performance(pred_xgb, 'prec', 'rec')

#### PR curves #### 
par(mar = c(5, 5, 3, 1) + 0.1,
    cex.axis = 1.6,
    cex.lab = 1.8,
    cex.main = 1.8)

# gMCS-Net
plot(perf_gmcs_pr,
     main = 'Precision-Recall Curve',
     xlab = 'Recall',
     ylab = 'Precision',
     col = '#2E507B',
     lwd = 4,
     xlim = c(0, 1),
     ylim = c(0, 1))

# Fixed-method 
lines(FoM$TPR, FoM$PPV, lwd = 3, col = '#FEDC97')
points(FoM$TPR, FoM$PPV, pch = 16, col = '#98845a', cex = 1)
points(FoM$TPR[3], FoM$PPV[3], pch = 16, col = '#cb8778', cex = 2)

# XGBoost
plot(perf_xgb_pr, add = TRUE, col = '#6E9D80', lwd = 4)


#### AUROC and AUPRC for gMCS-Net and XGBoost ####

performance(pred_gmcs, 'auc')@y.values[[1]]     
performance(pred_xgb, 'auc')@y.values[[1]]     
performance(pred_gmcs, 'aucpr')@y.values[[1]]
performance(pred_xgb, 'aucpr')@y.values[[1]]
