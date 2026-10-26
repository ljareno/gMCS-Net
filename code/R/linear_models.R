
# ==============================================================================
# Penalized linear models: Lasso and ElasticNet
# ==============================================================================
#
# IDEA
# ----
# ONE model is trained per gene: for each gene, its essentiality in each cell
# line is predicted from the full expression profile of that cell line (386 genes).
# This is the standard approach in DepMap to predict essentiality from expression.
#
# Why not the same design as XGBoost (profile with the gene 'knocked out', - 5)?
# In a linear model, the prediction with gene k knocked out minus the wild-type
# prediction is always  beta_k * (-5): the SAME in every cell line. That is, the
# model could only learn one constant per gene (= the gene mean).
# With one model per gene, instead, the prediction does change across cell lines.
#
# Lasso (alpha = 1): L1 penalty -> selects a few predictor genes.
# ElasticNet (alpha = 0.5): mix of L1 and L2 -> selects groups of correlated genes.
# The penalty strength (lambda) is chosen by inner cross-validation using ONLY
# the training cell lines of each fold.
#
# OUTPUTS (folder out_dir)
#   Lasso_predictions.rds / ElasticNet_predictions.rds (same format as XGBoost: genes x cell lines)
#   linear_models_metrics.csv (metrics as in Fig. 1a)
# ==============================================================================


########## Libraries ##########

library(glmnet)
library(preprocessCore)
library(ROCR)


########## Parameters ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
base_dir <- '.' # repository folder
out_dir <- file.path(base_dir, 'results/linear_models')

models <- c(Lasso = 1, ElasticNet = 0.5) # alpha value of each model
n_inner_folds <- 5 # folds of the inner cross-validation (to choose lambda)
ess_cutoff <- -0.6
target_recall <- 0.742

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
source(file.path(base_dir, 'code/R/AuxFunctions.R'))   # get_metrics()


########## Data ##########

CRISPR <- as.matrix(read.delim(file.path(base_dir, 'data/CRISPR.txt'), header = FALSE))
Expression <- as.matrix(read.delim(file.path(base_dir, 'data/Expression.txt'), header = FALSE))
genes_index <- read.delim(file.path(base_dir, 'data/genes_index.txt'), header = FALSE)
cell_index <- read.delim(file.path(base_dir, 'data/cell_index.txt'), header = FALSE)

dimnames(CRISPR) <- list(cell_index$V1, genes_index$V1) # rows = cell lines, columns = genes
dimnames(Expression) <- list(cell_index$V1, genes_index$V1)

# Same normalisation as XGBoost: quantile normalisation of each cell line.
# normalize.quantiles() normalises columns, so the matrix is transposed (genes x cell lines) and back.
Expression_norm <- t(normalize.quantiles(t(Expression)))
dimnames(Expression_norm) <- dimnames(Expression)


########## Folds ##########

# Same fold assignment as gMCS-Net (K_fold_cross_validation.R) and XGBoost (metrics.R)
set.seed(123)
sets <- sample(1:5, 1103, replace = TRUE)

# Sanity check: the test cell lines of fold 1 must match those in the fold file
fold1 <- read.table(file.path(base_dir, 'data/fold_1_data.txt'), header = TRUE, sep = '\t', stringsAsFactors = FALSE)
stopifnot(setequal(cell_index$V1[sets == 1], unique(fold1$cell_line[fold1$group == 'Test'])))
rm(fold1)


########## Lasso and ElasticNet ##########

# Empty matrices for the predictions (cell lines x genes) and for the number of selected genes (folds x genes)
pred <- lapply(models, function(a) CRISPR * NA)
n_selected <- lapply(models, function(a) matrix(NA, nrow = 5, ncol = ncol(CRISPR)))

for (trial in 1:5) {
  cat('fold: ', trial, '\n')
  test  <- sets == trial
  train <- !test # as in XGBoost: all cell lines not in the test set

  X_train <- Expression_norm[train, ]
  X_test <- Expression_norm[test, ]

  # Inner folds to choose lambda. They are fixed once per outer fold so that
  # Lasso and ElasticNet use exactly the same partitions.
  set.seed(trial)
  inner_folds <- sample(rep(1:n_inner_folds, length.out = sum(train)))

  for (j in 1:ncol(CRISPR)) {
    y_train <- CRISPR[train, j] # essentiality of gene j in the training cell lines

    for (m in names(models)) {
      # cv.glmnet: fits the model for many lambda values and picks the one with the lowest
      # inner cross-validation error. glmnet standardises the predictors internally.
      fit <- cv.glmnet(X_train, y_train, alpha = models[[m]], foldid = inner_folds)

      pred[[m]][test, j] <- predict(fit, X_test, s = 'lambda.min')
      n_selected[[m]][trial, j] <- sum(coef(fit, s = 'lambda.min')[-1] != 0) # genes with non-zero coefficient
    }
  }
}


########## Save predictions ##########

# Same format as XGBoost_predictions.rds: genes x cell lines, with names
for (m in names(models)) {
  saveRDS(list(pred = t(pred[[m]]),
               folds = sets,
               alpha = models[[m]],
               n_selected_genes = n_selected[[m]],
               glmnet_version = as.character(packageVersion('glmnet'))),
          file.path(out_dir, paste0(m, '_predictions.rds')))}


########## Metrics ##########

isEssential <- CRISPR <= ess_cutoff

metrics <- do.call(rbind, lapply(names(models), function(m) {
  p <- pred[[m]]

  # Cut-off giving the same recall as in Figure 1 (0.742)
  cutoff <- sort(p[isEssential])[ceiling(target_recall * sum(isEssential))]

  # Lower (more negative) predictions = more essential, hence the minus sign for ROC/PR curves
  roc_obj <- prediction(-as.vector(p), as.vector(isEssential))
  data.frame(method = m,
             cutoff = round(cutoff, 3),
             get_metrics(table(isEssential, p <= cutoff)),
             pearson = round(cor(as.vector(CRISPR), as.vector(p)), 3),
             spearman = round(cor(as.vector(CRISPR), as.vector(p), method = 'spearman'), 3),
             AUROC = round(performance(roc_obj, 'auc')@y.values[[1]], 3),
             AUPRC = round(performance(roc_obj, 'aucpr')@y.values[[1]], 3),
             median_selected_genes = median(n_selected[[m]]))
}))

print(metrics)
#write.csv(metrics, file.path(out_dir, 'linear_models_metrics.csv'), row.names = FALSE)
