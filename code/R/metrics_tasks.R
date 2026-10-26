# Evaluate gMCS-Net trained with the gMCSs of all Human-GEM metabolic tasks (data/tasks/).
# Reads the test rows of the five task-based folds (data/tasks/fold_k_data.txt) and the
# corresponding cross-validation 'delta' predictions (knockout - wild type) in
# results/tasks/cross-validation/, discards the wild-type rows ('no_gene') and computes
# the Pearson and Spearman correlations with the DepMap CRISPR score and the binary
# classification metrics (essential if score <= -0.6; predicted essential if
# prediction < -0.591).
# Requires get_metrics() from AuxFunctions.R to be loaded (e.g. source('./code/R/AuxFunctions.R')).

########## Libraries ##########

library(readr)


########## Results gMCS-Net all-tasks ##########

# Test rows of each fold, stacked in fold order
test_rows_all <- lapply(1:5, function(i) {
# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
  file_path <- sprintf('./data/tasks/fold_%d_data.txt', i)
  df <- read.table(file_path, header = TRUE, sep = '\t', stringsAsFactors = FALSE)
  subset(df, group == 'Test')
})

test_data <- do.call(rbind, test_rows_all)
test_data <- test_data[,-4]

# Test predictions of each fold, in the same order as test_data
test_predictions <- unlist(lapply(1:5, function(i) {
  file_path <- sprintf('./results/tasks/cross-validation/test_predictions_delta_fold%d_seed0.txt', i)
  df <- read.table(file_path, header = FALSE, sep = '\t', stringsAsFactors = FALSE)
  df[[1]]
}))

test_data$pred <- test_predictions
test_data <- data.frame(test_data, row.names = NULL)

# Remove the wild-type rows
gMCS_Net_tasks_results <- test_data[-which(test_data$gene == 'no_gene'),]


#### Metrics ####

pear_gMCSNet_tasks <- cor(gMCS_Net_tasks_results$essentiality, gMCS_Net_tasks_results$pred)
spear_gMCSNet_tasks <- cor(gMCS_Net_tasks_results$essentiality, gMCS_Net_tasks_results$pred, method = 'spearman')

get_metrics(table(gMCS_Net_tasks_results$essentiality <= -0.6, gMCS_Net_tasks_results$pred < -0.591))


