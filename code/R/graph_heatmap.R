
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


########## Data ##########

CRISPR <- read.delim('D:/Laura/gMCS-Net/data/CRISPR.txt', header = FALSE)

genes_index <- read.delim('D:/Laura/gMCS-Net/data/genes_index.txt', header = FALSE)
cell_index <- read.delim("D:/Laura/gMCS-Net/data/cell_index.txt", header = FALSE)
cell_lines_data <- read_excel("D:/Laura/gMCS-Net/data/cell_lines.xlsx")


########## gMCS-Net LELO results ##########

test_rows_all <- lapply(1:5, function(i) {
  file_path <- sprintf("D:/Laura/gMCS-Net/data/fold_%d_data_LELO.txt", i)
  df <- read.table(file_path, header = TRUE, sep = "\t", stringsAsFactors = FALSE)
  subset(df, group == "Test")
})

test_LELO <- do.call(rbind, test_rows_all)
test_LELO <- test_LELO[,-4]

test_predictions <- unlist(lapply(1:5, function(i) {
  file_path <- sprintf("D:/Laura/gMCS-Net/results/LELO/sd5/test_predictions_LELO_fold%d_sd5.txt", i)
  df <- read.table(file_path, header = FALSE, sep = "\t", stringsAsFactors = FALSE)
  df[[1]]
}))

test_LELO$pred <- test_predictions
test_LELO <- data.frame(test_LELO, row.names = NULL)


########## Delta recalibration ##########

mat_ess <- test_LELO |>
  select(cell_line, gene, essentiality) |>
  pivot_wider(names_from = gene, values_from = essentiality) |>
  column_to_rownames("cell_line")

mat_pred <- test_LELO |>
  select(cell_line, gene, pred) |>
  pivot_wider(names_from = gene, values_from = pred) |>
  column_to_rownames("cell_line")

mat_ess <- as.matrix(mat_ess)
mat_pred <- as.matrix(mat_pred)

# Identify the 'no_gene' column
no_gene_col <- which(colnames(mat_pred) == "no_gene")

# Remove no KO effect
pred_matrix_LELO_nogene <- mat_pred - mat_pred[,no_gene_col]

LELO_nogene <- as.data.frame(pred_matrix_LELO_nogene) %>%
  rownames_to_column(var = "cell_line") %>% 
  pivot_longer(cols = -cell_line, names_to = "gene", values_to = "pred") 

LELO_nogene_ess <- as.data.frame(mat_ess) %>%
  rownames_to_column(var = "cell_line") %>% 
  pivot_longer(cols = -cell_line, names_to = "gene", values_to = "essentiality") 

LELO_nogene$essentiality <- LELO_nogene_ess$essentiality
LELO_nogene <- LELO_nogene[-which(LELO_nogene$gene == 'no_gene'),]


########## Data preparation ##########

# Align metadata with cell_index and rename id
cell_lines_data <- cell_lines_data[match(cell_index$V1, cell_lines_data$ModelID),]
colnames(cell_lines_data)[1] <- 'cell_line'

# Join predictions/labels with metadata
LELO_nogene <- LELO_nogene %>%
  left_join(cell_lines_data, by = "cell_line")

# Build gene x cell matrices (essentiality / predictions)
data_LELO_exp <- LELO_nogene[,c('cell_line', 'gene', 'essentiality')] 
matrix_LELO_exp <- data_LELO_exp %>%
  pivot_wider(names_from = cell_line, values_from = essentiality) %>%
  column_to_rownames(var = "gene")

data_LELO_pred <- LELO_nogene[,c('cell_line', 'gene', 'pred')] 
matrix_LELO_pred <- data_LELO_pred %>%
  pivot_wider(names_from = cell_line, values_from = pred) %>%
  column_to_rownames(var = "gene")

# Convert to matrix without reordering columns by tissue
matrix_LELO_exp <- as.matrix(matrix_LELO_exp)
matrix_LELO_pred <- as.matrix(matrix_LELO_pred)

# Clip values for visualization (both matrices)
matrix_LELO_exp_plot <- apply(matrix_LELO_exp, c(1,2), squish, range = c(-2.5, 0.5))
matrix_LELO_pred_plot <- apply(matrix_LELO_pred, c(1,2), squish, range = c(-2.5, 0.5))

# Order genes by experimental essentiality mean (descending)
row_means <- rowMeans(matrix_LELO_exp, na.rm = TRUE)
row_order_mean <- order(row_means, decreasing = TRUE)

matrix_LELO_exp_ordered  <- matrix_LELO_exp_plot[row_order_mean, ]
matrix_LELO_pred_ordered <- matrix_LELO_pred_plot[row_order_mean, ]


########## Heatmaps ##########

#### Colors ####
ColRamp <- c('#0a2239', '#1e3d59', '#3a7ca5', '#82aee0', '#e0f7fa', '#f4a261')

col_fun <- circlize::colorRamp2(seq(-2.5, 0.5, length.out = length(ColRamp)), ColRamp)

#### Heatmaps without tissue separation ####
ht_LELO_exp <- Heatmap(
  matrix_LELO_exp_ordered,
  name = "Essentiality",
  col = col_fun,
  show_row_names = FALSE,
  show_column_names = FALSE,
  cluster_rows = FALSE,
  cluster_columns = FALSE,
  row_title = "DepMap",
  row_title_gp = gpar(fontsize = 24),
  show_heatmap_legend = FALSE)

ht_LELO_pred <- Heatmap(
  matrix_LELO_pred_ordered,
  name = "Essentiality",
  col = col_fun,
  show_row_names = FALSE,
  show_column_names = FALSE,
  cluster_rows = FALSE,
  cluster_columns = FALSE,
  row_title = "gMCS-Net LELO",
  row_title_gp = gpar(fontsize = 24),
  show_heatmap_legend = FALSE)

ht_LELO_list <- ht_LELO_exp %v% ht_LELO_pred

#### Manual legend ####
lg_title_gp  <- gpar(fontsize = 18, fontface = "bold")
lg_labels_gp <- gpar(fontsize = 16)

lgd_ess <- Legend(
  title = "Essentiality",
  col_fun = col_fun,
  direction = "horizontal",
  legend_width = unit(140, "mm"),
  grid_height = unit(5, "mm"),
  title_gp  = lg_title_gp,
  labels_gp = lg_labels_gp)

lgd_pack <- packLegend(lgd_ess, direction = "horizontal", gap = unit(10, "mm"))

#### Draw ####
draw(ht_LELO_list,
     merge_legend = FALSE,
     gap = unit(3, "mm"),
     legend_grouping = "adjusted",
     heatmap_legend_side = "bottom",
     annotation_legend_side = "right",
     heatmap_legend_list = list(lgd_pack))




