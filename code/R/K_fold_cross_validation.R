# Create the 5-fold cross-validation split used to train and evaluate gMCS-Net.
# Reads the DepMap CRISPR essentiality matrix (CRISPR.txt, cell lines x genes) with its
# cell-line and gene indices, converts it to long format (one row per cell line and gene)
# and adds a wild-type row per cell line (gene = 'no_gene', essentiality = 0).
# Cell lines (1,103) are randomly assigned to 5 groups (set.seed(123)); in fold i, group i
# is the test set, group (i mod 5) + 1 the validation set and the rest the training set,
# so all genes of a cell line fall in the same set.
# Output: data/fold_1_data.txt ... fold_5_data.txt (columns cell_line, gene,
# essentiality, group).



########## Libraries ##########

library(tidyverse)


########## Data ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
CRISPR <- read.delim('./data/CRISPR.txt', header = FALSE)
cell_index <- read.delim('./data/cell_index.txt', header = FALSE)
gene_index <- read.delim('./data/genes_index.txt', header = FALSE)

# Label rows with cell-line IDs and columns with gene IDs
rownames(CRISPR) <- cell_index$V1
colnames(CRISPR) <- gene_index$V1


########## CRISPR in long format ########## 

cell_lines <- rownames(CRISPR)

# Add a wild-type (no knockout) row per cell line with essentiality = 0
no_KO <- data.frame(cell_line = cell_lines, 
                    gene = rep('no_gene', length(cell_lines)), 
                    essentiality = 0)
rownames(no_KO) <- NULL

CRISPR_long <- CRISPR %>%
  rownames_to_column(var = 'cell_line') %>% 
  pivot_longer(cols = -cell_line, names_to = 'gene', values_to = 'essentiality') 

CRISPR_long <- rbind(CRISPR_long, no_KO)


########## K-fold cross-validation ########## 

set.seed(123)

# Assign each cell line to one of 5 groups
groups <- sample(1:5, 1103, replace = T)
names(groups) <- cell_index$V1

for (i in 1:5) {
  
  test_lines <- names(groups[groups == i])
  val_lines <- names(groups[groups == ((i %% 5) + 1)])
  train_lines <- setdiff(cell_index$V1, c(test_lines, val_lines))
  
  # Label every row by the set its cell line belongs to
  group_vec <- ifelse(CRISPR_long$cell_line %in% test_lines, 'Test',
                      ifelse(CRISPR_long$cell_line %in% val_lines, 'Validation', 'Train'))
  
  CRISPR_long$group <- group_vec
  
  # Save one file per fold
  write.table(CRISPR_long,
              file = paste0('./data/fold_', i, '_data.txt'),
              sep = '\t', 
              row.names = FALSE, 
              col.names = TRUE)
}

