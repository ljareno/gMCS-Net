# Build the input data for gMCS-Net using the gMCSs of all 57 Human-GEM metabolic tasks
# instead of only those of biomass production.
# It writes data/tasks/ with the same files (and file names) as data/, so train.py and
# predict.py can be run on it without changes:
#
#     python train.py --data ../../data/tasks ...
#
# Everything else is kept identical to the biomass model so that both can be compared:
#   - same DepMap release (24Q4, 'DepMap 24Q4 Public' on figshare)
#   - same 1,103 cell lines, in the same order (cell_index.txt)
#   - same train/validation/test partition in each fold (set.seed(123))
#
# Inputs
#   data/gMCSs_tasks.txt: gMCSs of the 57 tasks (columns = ENSEMBL IDs)
#   data/genes_index_tasks.txt: SYMBOL, ENTREZ and ENSEMBL of those genes
#   data/cell_index.txt: the 1,103 cell lines of the biomass model
#   data/CRISPR.txt, data/Expression.txt, data/genes_index.txt, data/fold_k_data.txt
#                                 biomass data, used only for consistency checks
#   depmap_dir/CRISPRGeneEffect.csv
#   depmap_dir/OmicsExpressionProteinCodingGenesTPMLogp1.csv
#
# Outputs (folder data/tasks/)
#   Expression.txt, CRISPR.txt, gMCSs.txt, genes_index.txt, cell_index.txt,
#   fold_1_data.txt ... fold_5_data.txt   (same format as in data/)


########## Libraries ##########

library(readr)
library(tidyverse)


########## Parameters ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
base_dir <- '.'   # repository folder
depmap_dir <- './data/DepMap_24Q4' # DepMap 24Q4 files
out_dir <- file.path(base_dir, 'data/tasks')

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)


########## Data ##########

#### gMCSs of all tasks ####

gMCSs_tasks <- as.matrix(read.delim(file.path(base_dir, 'data/gMCSs_tasks.txt'), check.names = FALSE))
genes_tasks <- read.delim(file.path(base_dir, 'data/genes_index_tasks.txt'), header = FALSE,
                          col.names = c('SYMBOL', 'ENTREZ', 'ENSEMBL'))
stopifnot(all(colnames(gMCSs_tasks) == genes_tasks$ENSEMBL))   # gMCS columns = genes, in the same order

#### Cell lines of the biomass model ####

cell_index <- read.delim(file.path(base_dir, 'data/cell_index.txt'), header = FALSE)$V1

#### DepMap 24Q4 ####

# Rows = cell lines (ModelID), columns = 'SYMBOL (ENTREZ)'
CRISPR_24Q4 <- data.frame(read_csv(file.path(depmap_dir, 'CRISPRGeneEffect.csv'), show_col_types = FALSE), check.names = FALSE)
rownames(CRISPR_24Q4) <- CRISPR_24Q4[, 1]
CRISPR_24Q4 <- as.matrix(CRISPR_24Q4[, -1])

Expression_24Q4 <- data.frame(read_csv(file.path(depmap_dir, 'OmicsExpressionProteinCodingGenesTPMLogp1.csv'), show_col_types = FALSE), check.names = FALSE)
rownames(Expression_24Q4) <- Expression_24Q4[, 1]
Expression_24Q4 <- as.matrix(Expression_24Q4[, -1])

# Keep only the ENTREZ ID from the column name: 'GCLC (2729)' -> '2729'
colnames(CRISPR_24Q4) <- sub('.*\\((\\d+)\\)$', '\\1', colnames(CRISPR_24Q4))
colnames(Expression_24Q4) <- sub('.*\\((\\d+)\\)$', '\\1', colnames(Expression_24Q4))

# All cell lines of the biomass model must be present in DepMap 24Q4
stopifnot(all(cell_index %in% rownames(CRISPR_24Q4)), all(cell_index %in% rownames(Expression_24Q4)))


########## Match genes ##########

# A gene is usable if it is present in both the 24Q4 CRISPR and expression data and has no
# NA in any of the 1,103 cell lines. If a gene is not usable, every gMCS containing it is
# removed (as for the biomass data). Removing gMCSs can leave genes that no longer belong
# to any gMCS; these are removed too. This is repeated until nothing changes.

# Logical vector: TRUE for the ENTREZ IDs that are usable (see above)
usable <- function(entrez) {
  ok <- entrez %in% colnames(CRISPR_24Q4) & entrez %in% colnames(Expression_24Q4)
  ok[ok] <- colSums(is.na(CRISPR_24Q4[cell_index, entrez[ok], drop = FALSE])) == 0 &
            colSums(is.na(Expression_24Q4[cell_index, entrez[ok], drop = FALSE])) == 0
  ok
}

gMCSs <- gMCSs_tasks
genes <- genes_tasks
repeat {
  genes_remove <- !usable(as.character(genes$ENTREZ))
  gMCSs_remove <- rowSums(gMCSs[, genes_remove, drop = FALSE]) > 0
  gMCSs <- gMCSs[!gMCSs_remove, !genes_remove, drop = FALSE]
  genes <- genes[!genes_remove, ]

  genes_no_gMCS <- colSums(gMCSs) == 0 # genes left without any gMCS
  gMCSs <- gMCSs[, !genes_no_gMCS, drop = FALSE]
  genes <- genes[!genes_no_gMCS, ]

  if (!any(genes_remove) && !any(genes_no_gMCS)) break
}

cat('Genes:', ncol(gMCSs_tasks), '->', ncol(gMCSs), '\n')
cat('gMCSs:', nrow(gMCSs_tasks), '->', nrow(gMCSs), '\n')
print(table(order = rowSums(gMCSs)))


########## Final matrices ##########

entrez <- as.character(genes$ENTREZ)
CRISPR_tasks <- CRISPR_24Q4[cell_index, entrez] # 1,103 cell lines x genes, in cell_index order
Expression_tasks <- Expression_24Q4[cell_index, entrez]
colnames(CRISPR_tasks) <- colnames(Expression_tasks) <- genes$ENSEMBL

# Same format as data/genes_index.txt: ENSEMBL, SYMBOL, ENTREZ (ENSEMBL goes first because
# it is the identifier used by data_cv.py, predict.py and the fold files)
genes_index <- genes[, c('ENSEMBL', 'SYMBOL', 'ENTREZ')]


########## Consistency check with the biomass data ##########

# For genes present in both models, the data must match data/CRISPR.txt and
# data/Expression.txt (same DepMap release and same cell lines).
CRISPR_bio <- as.matrix(read.delim(file.path(base_dir, 'data/CRISPR.txt'), header = FALSE))
Expression_bio <- as.matrix(read.delim(file.path(base_dir, 'data/Expression.txt'), header = FALSE))
genes_bio <- read.delim(file.path(base_dir, 'data/genes_index.txt'), header = FALSE)$V1
colnames(CRISPR_bio) <- colnames(Expression_bio) <- genes_bio

common <- intersect(genes_bio, genes_index$ENSEMBL)
cat('Genes shared with the biomass model:', length(common), 'of', length(genes_bio), '\n')

# CRISPR: must be identical
stopifnot(max(abs(CRISPR_tasks[, common] - CRISPR_bio[, common])) < 1e-8)

# Expression: identical except for 7 cell lines that have more than one RNA-seq profile
# in DepMap, where the biomass data used a different profile. The biomass values are used
# so that common genes have exactly the same input in both models.
dif <- abs(Expression_tasks[, common] - Expression_bio[, common]) > 1e-8
cat('Cell lines whose expression differs from the biomass data:', paste(rownames(dif)[rowSums(dif) > 0], collapse = ', '), '\n')
Expression_tasks[, common] <- Expression_bio[, common]


########## Save data ##########

write.table(cell_index, file.path(out_dir, 'cell_index.txt'), sep = '\t', row.names = FALSE, col.names = FALSE)
write.table(genes_index, file.path(out_dir, 'genes_index.txt'), sep = '\t', row.names = FALSE, col.names = FALSE)
write.table(Expression_tasks, file.path(out_dir, 'Expression.txt'), sep = '\t', row.names = FALSE, col.names = FALSE)
write.table(CRISPR_tasks, file.path(out_dir, 'CRISPR.txt'), sep = '\t', row.names = FALSE, col.names = FALSE)
write.table(gMCSs, file.path(out_dir, 'gMCSs.txt'), sep = '\t', row.names = FALSE, col.names = TRUE)


########## K-fold cross-validation ##########

# As in K_fold_cross_validation.R: same cell-line groups as the biomass model.

CRISPR <- as.data.frame(CRISPR_tasks)

# Add a wild-type (no knockout) row per cell line with essentiality = 0
no_KO <- data.frame(cell_line = cell_index,
                    gene = rep('no_gene', length(cell_index)),
                    essentiality = 0)

CRISPR_long <- CRISPR %>%
  rownames_to_column(var = 'cell_line') %>%
  pivot_longer(cols = -cell_line, names_to = 'gene', values_to = 'essentiality')

CRISPR_long <- rbind(CRISPR_long, no_KO)

set.seed(123)

groups <- sample(1:5, 1103, replace = T)
names(groups) <- cell_index

for (i in 1:5) {

  test_lines <- names(groups[groups == i])
  val_lines <- names(groups[groups == ((i %% 5) + 1)])
  train_lines <- setdiff(cell_index, c(test_lines, val_lines))

  group_vec <- ifelse(CRISPR_long$cell_line %in% test_lines, 'Test',
                      ifelse(CRISPR_long$cell_line %in% val_lines, 'Validation', 'Train'))

  CRISPR_long$group <- group_vec

  # Check: each cell line is in the same set as in the biomass fold
  fold_bio <- read.delim(file.path(base_dir, sprintf('data/fold_%d_data.txt', i)), stringsAsFactors = FALSE)
  group_bio <- tapply(fold_bio$group, fold_bio$cell_line, `[`, 1)
  group_new <- tapply(CRISPR_long$group, CRISPR_long$cell_line, `[`, 1)
  stopifnot(all(group_new[names(group_bio)] == group_bio))

  # Save one file per fold
  write.table(CRISPR_long,
              file = file.path(out_dir, paste0('fold_', i, '_data.txt')),
              sep = '\t',
              row.names = FALSE,
              col.names = TRUE)
}

cat('Data saved in', out_dir, '\n')
