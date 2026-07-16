
########## Libraries ##########

library(tidyverse)


########## Data ##########

CRISPR <- read.delim('D:/Laura/gMCS-Net/data/CRISPR.txt', header = FALSE)
cell_index <- read.delim('D:/Laura/gMCS-Net/data/cell_index.txt', header = FALSE)
gene_index <- read.delim('D:/Laura/gMCS-Net/data/genes_index.txt', header = FALSE)

# Name axes for clarity
rownames(CRISPR) <- cell_index$V1
colnames(CRISPR) <- gene_index$V1


########## CRISPR in long format ########## 

cell_lines <- rownames(CRISPR)

# Add wild-type with essentiality = 0
no_KO <- data.frame(cell_line = cell_lines, 
                    gene = rep('no_gene', length(cell_lines)), 
                    essentiality = 0)
rownames(no_KO) <- NULL

CRISPR_long <- CRISPR %>%
  rownames_to_column(var = "cell_line") %>% 
  pivot_longer(cols = -cell_line, names_to = "gene", values_to = "essentiality") 

CRISPR_long <- rbind(CRISPR_long, no_KO)


########## K-fold cross-validation ########## 

set.seed(123)

groups <- sample(1:5, 1103, replace = T)
names(groups) <- cell_index$V1

for (i in 1:5) {
  
  test_lines <- names(groups[groups == i])
  val_lines <- names(groups[groups == ((i %% 5) + 1)])
  train_lines <- setdiff(cell_index$V1, c(test_lines, val_lines))
  
  group_vec <- ifelse(CRISPR_long$cell_line %in% test_lines, "Test",
                      ifelse(CRISPR_long$cell_line %in% val_lines, "Validation", "Train"))
  
  CRISPR_long$group <- group_vec
  
  # Save one file per fold
  write.table(CRISPR_long,
              file = paste0("D:/Laura/gMCS-Net/data/fold_", i, "_data_LELO.txt"),
              sep = "\t", 
              row.names = FALSE, 
              col.names = TRUE)
  
  
}

