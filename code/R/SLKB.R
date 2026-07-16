
########## Libraries ##########

library(dplyr)
library(tibble)
library(tidyr)
library(readr)
library(tidyverse)
library(ggplot2)
library(stringr)


########## Data ##########

SLKB_features <- read_csv('D:/Laura/gMCS-Net/results/SLKB/SLKB_filtered.csv')
gene_index <- read.delim('D:/Laura/gMCS-Net/data/genes_index.txt', header = FALSE)
ACH_SLKB <- c('ACH-000956', 'ACH-000219', 'ACH-000681', 'ACH-000756', 'ACH-000801', 'ACH-000632', 'ACH-001524', 'ACH-000915', 'ACH-000995', 'ACH-000551', 'ACH-001554', 'ACH-000881', 'ACH-000022', 'ACH-000307')
cell_index <- read.delim('D:/Laura/gMCS-Net/data/cell_index.txt', header = FALSE)

doub_KO <- read.delim('D:/Laura/gMCS-Net/results/SLKB/slkb_predictions.txt', header = FALSE)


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


########## SLKB data.frame ##########

no_gene <- data.frame(cell_line = unique(SLKB_features$cell_line_origin), 
                      cell_line_ACH = ACH_SLKB,
                      pred_no_gene = doub_KO$V1[1577:1590])

SLKB_pred <- data.frame(gene1_symbol = SLKB_features$gene_1, 
                        gene1_ensembl = gene_index$V1[match(SLKB_features$gene_1, gene_index$V2)], 
                        gene2_symbol = SLKB_features$gene_2, 
                        gene2_ensembl = gene_index$V1[match(SLKB_features$gene_2, gene_index$V2)], 
                        cell_line = SLKB_features$cell_line_origin,
                        cell_line_ACH = no_gene$cell_line_ACH[match(SLKB_features$cell_line_origin, no_gene$cell_line)],
                        doub_KO = doub_KO$V1[1:1576])


#### Corrected prediction  + essentiality gene 1 + gene 2 ####

# Join predicted and real essentiality for gene 1
result <- SLKB_pred %>%
  left_join(LELO_nogene %>% 
              select(cell_line, gene, pred),
            by = c("cell_line_ACH" = "cell_line",
                   "gene1_ensembl" = "gene")) %>%
  rename(pred_gene1 = pred)
pred_gene1 <- result$pred_gene1

# Essentiality of gene 1
result <- SLKB_pred %>%
  left_join(LELO_nogene %>% 
              select(cell_line, gene, essentiality),
            by = c("cell_line_ACH" = "cell_line",
                   "gene1_ensembl" = "gene")) %>%
  rename(ess_gene1 = essentiality)
ess_gene1 <- result$ess_gene1

# Predicted essentiality for gene 2
result <- SLKB_pred %>%
  left_join(LELO_nogene %>% 
              select(cell_line, gene, pred),
            by = c("cell_line_ACH" = "cell_line",
                   "gene2_ensembl" = "gene")) %>%
  rename(pred_gene2 = pred)
pred_gene2 <- result$pred_gene2

# Real essentiality for gene 2
result <- SLKB_pred %>%
  left_join(LELO_nogene %>% 
              select(cell_line, gene, essentiality),
            by = c("cell_line_ACH" = "cell_line",
                   "gene2_ensembl" = "gene")) %>%
  rename(ess_gene2 = essentiality)
ess_gene2 <- result$ess_gene2


#### Delta recalibration doub KO ####

# Add no-gene baseline to SLKB prediction and correct double-KO prediction by subtracting baseline
SLKB_pred$no_gene <- no_gene$pred_no_gene[match(SLKB_pred$cell_line, no_gene$cell_line)]
doub_KO_nogene <- SLKB_pred$doub_KO - SLKB_pred$no_gene


#### Final data frame ####

SLKB_data <- data.frame(gene1_symbol = SLKB_features$gene_1, 
                        gene1_ensembl = gene_index$V1[match(SLKB_features$gene_1, gene_index$V2)], 
                        ess_g1_real = ess_gene1, 
                        ess_g1_pred = pred_gene1,
                        gene2_symbol = SLKB_features$gene_2, 
                        gene2_ensembl = gene_index$V1[match(SLKB_features$gene_2, gene_index$V2)],
                        ess_g2_real = ess_gene2, 
                        ess_g2_pred = pred_gene2,
                        cell_line = SLKB_features$cell_line_origin,
                        cell_line_ACH = no_gene$cell_line_ACH[match(SLKB_features$cell_line_origin, no_gene$cell_line)],
                        doub_KO = doub_KO_nogene)

# Add original SLKB feature columns
SLKB_data <- cbind(SLKB_data, SLKB_features[,5:20])

#write.csv(SLKB_data, "D:/Laura/gMCS-Net/results/SLKB/SLKB_data.csv", row.names = FALSE)


########## Results ##########

# Load final results including predicted SLKB scores
SLKB_results <- read_csv('D:/Laura/gMCS-Net/results/SLKB/SLKB_data_with_pred_1118.csv')

# List metrics 
metric_info <- tibble(var = c("gemini_score_SL_score_Strong",
                              "horlbeck_score_SL_score",
                              "mageck_score_SL_score",
                              "mageck_score_Z_SL_score",
                              "median_nb_score_SL_score",
                              "median_nb_score_Z_SL_score",
                              "sgrna_derived_nb_score_SL_score"),
                      method = c("GEMINI score",
                                 "Horlbeck score",
                                 "MAGeCK score",
                                 "MAGeCK Z score",
                                 "Median-NB score",
                                 "Median-NB Z score",
                                 "sgRNA-NB score"))

width_limit <- 22


########## Correlations ########## 

# Uncentered correlation coefficient function
nccor <- function(x, y, na.rm = FALSE) {
  stopifnot(length(x) == length(y))
  if (na.rm) {
    ok <- is.finite(x) & is.finite(y)
    x <- x[ok]; y <- y[ok]
  }
  sum(x * y) / sqrt(sum(x^2) * sum(y^2))
}

SLKB_nccorr <- metric_info %>%
  mutate(corr_base = map_dbl(var, ~ nccor(SLKB_results[[.x]], SLKB_results[[paste0(.x, "_pred_base")]], use = "pairwise")),
         corr_full = map_dbl(var, ~ nccor(SLKB_results[[.x]], SLKB_results[[paste0(.x, "_pred_full")]], use = "pairwise"))) %>%
  pivot_longer(cols = starts_with("corr"), names_to = "model", values_to = "correlation") %>%
  mutate(correlation = round(correlation, 3),
         model = recode(model, corr_base = "Base", corr_full = "Full"),
         method_wrapped = str_wrap(method, width = width_limit))

SLKB_nccorr$SLKB_corr_pos <- as.numeric(factor(SLKB_nccorr$method_wrapped)) * 2

# Plot Pearson correlations
ggplot(SLKB_nccorr, aes(x = SLKB_corr_pos, y = correlation, fill = model)) +
  geom_bar(stat = "identity", position = "dodge", width = 1, color = NA) +
  theme_minimal() +
  theme(legend.position = "top",
        legend.title = element_blank(),
        legend.text = element_text(size = rel(1.5), margin = margin(r = 10)),
        legend.key = element_rect(fill = "transparent", colour = NA),
        axis.text.x = element_text(hjust = 0.5, vjust = 1, lineheight = 0.9, margin = margin(6, 0, 6, 0), size = rel(2), colour = "black"),
        axis.text.y = element_text(margin = margin(0, 6, 0, 6), size = rel(2), colour = "black"),
        axis.title.x = element_blank(),
        axis.title.y = element_text(size = rel(2), margin = margin(0, 4, 0, 0)),
        plot.title = element_text(size = rel(2.8), face = "bold", hjust = 0.5, margin = margin(t = 10, b = 10)), 
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.background = element_rect(fill = "white", colour = "black", linewidth = 1),
        plot.background = element_rect(fill = "white", colour = NA),
        axis.ticks = element_line(color = "black", linewidth = 0.5),
        axis.ticks.length = unit(0.25, "cm")) +
  scale_fill_manual(values = c("#FFE5C3", "#D1EAD0"), 
                    labels = c("Base Model", "Full Model")) +
  scale_x_continuous(breaks = sort(unique(SLKB_corr$SLKB_corr_pos)),
                     labels = levels(factor(SLKB_corr$method))) +
  scale_y_continuous(expand = expansion(mult = c(0.001, 0.02))) + 
  labs(y = "Uncentered correlation ", 
       title = "Correlation between predicted and observed SLKB scores")


########## Bootstrap ##########

#### Required functions ####

# Function to compute R² (Coefficient of Determination)
calc_r2 <- function(actual, pred) {
  output <- summary(lm(actual ~ 0 + pred))
  return(output$r.squared)
}

# Main function: Paired bootstrap to compare Base vs Full model
run_paired_bootstrap <- function(data, target_var, n_boot = 20000, probs = c(0.025, 0.975)) {
  
  # Construct column names for base and full predictions
  col_base <- paste0(target_var, "_pred_base")
  col_full <- paste0(target_var, "_pred_full")
  
  # Check required columns exist
  if(!all(c(col_base, col_full) %in% names(data))) {
    return(NULL)
  }
  
  # Select relevant columns and remove rows containing NA
  df_clean <- data %>%
    select(all_of(c(target_var, col_base, col_full))) %>%
    drop_na()
  
  actual <- df_clean[[target_var]]
  pred_base <- df_clean[[col_base]]
  pred_full <- df_clean[[col_full]]
  n <- length(actual)
  
  # Compute observed R² values
  r2_base_obs <- calc_r2(actual, pred_base)
  r2_full_obs <- calc_r2(actual, pred_full)
  delta_obs <- r2_full_obs - r2_base_obs
  
  # Initialize vector to store bootstrap differences
  set.seed(123)
  boot_diffs <- numeric(n_boot)
  
  # Paired bootstrap: sample indices and compute delta R²
  for(i in 1:n_boot) {
    idx <- sample.int(n, n, replace = TRUE)
    r2_b_boot <- calc_r2(actual[idx], pred_base[idx])
    r2_f_boot <- calc_r2(actual[idx], pred_full[idx])
    boot_diffs[i] <- r2_f_boot - r2_b_boot
  }
  
  # Compute p-value: proportion of bootstrap deltas <= 0
  # H0: Delta <= 0; H1: Delta > 0
  # P-valor = Proportion of samples where improvement was <= 0
  p_value <- mean(boot_diffs <= 0)
  
  # Compute confidence intervals (95%)
  ci <- quantile(boot_diffs, probs = probs)
  
  list(
    Variable = target_var,
    R2_Base = r2_base_obs,
    R2_Full = r2_full_obs,
    Delta_R2 = delta_obs,
    P_Value = p_value,
    CI_Lower = ci[1],
    CI_Upper = ci[2],
    Boot_Dist = boot_diffs)
}

#### Analysis ####

# Detect all target variables (columns ending in "_pred_base")
target_candidates <- names(SLKB_results) %>%
  str_subset("_pred_base$") %>%
  str_remove("_pred_base$")

# Run bootstrap for each metric
results_list <- map(target_candidates, ~run_paired_bootstrap(SLKB_results, .x))

# Convert results into data frame (excluding full bootstrap distributions)
results_df <- results_list %>%
  map_dfr(~discard(.x, names(.x) == "Boot_Dist")) %>%
  arrange(P_Value)


#### Visualization ####

# Build dataset with bootstrap ΔR² distributions
plot_data <- results_list %>%
  map_dfr(~data.frame(Variable = .x$Variable, Delta_R2 = .x$Boot_Dist))

names(results_df$P_Value) <- results_df$Variable

# Add significance labels
results_df <- results_df %>%
  mutate(
    sig = case_when(
      P_Value < 0.001 ~ "***",
      P_Value < 0.01  ~ "**",
      P_Value < 0.05  ~ "*",
      TRUE            ~ ""))

plot_data2 <- plot_data %>%
  left_join(results_df %>% select(Variable, sig), by = "Variable")

# Determine y-position for significance markers
sig_positions <- plot_data2 %>%
  group_by(Variable) %>%
  summarise(y_pos = max(Delta_R2) * 1.05) 

# Pretty labels for plotting
pretty_labels <- metric_info$method
names(pretty_labels) <- metric_info$var

width_limit <- 22  

# Wrap labels and apply consistent ordering
plot_data2$Variable_pretty  <- str_wrap(pretty_labels[plot_data2$Variable], width = width_limit)
results_df$Variable_pretty  <- str_wrap(pretty_labels[results_df$Variable], width = width_limit)
sig_positions$Variable_pretty <- str_wrap(pretty_labels[sig_positions$Variable], width = width_limit)

original_names_sorted <- sort(names(pretty_labels))
ordered_levels <- str_wrap(pretty_labels[original_names_sorted], width = width_limit)

plot_data2$Variable_pretty  <- factor(plot_data2$Variable_pretty, levels = ordered_levels)
results_df$Variable_pretty  <- factor(results_df$Variable_pretty, levels = ordered_levels)
sig_positions$Variable_pretty <- factor(sig_positions$Variable_pretty, levels = ordered_levels)

# Plot bootstrap ΔR² distributions
ggplot(plot_data2, aes(x = Variable_pretty, y = Delta_R2, fill = Variable)) +
  geom_violin(alpha = 0.6, trim = FALSE, width = 1.2, color = NA) +
  geom_boxplot(width = 0.18, outlier.shape = NA, alpha = 0.35) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#464546") +
  geom_text(data = results_df %>% left_join(sig_positions, by = "Variable_pretty"),
            aes(x = Variable_pretty, y = y_pos, label = sig),
            size = 10, vjust = 0, inherit.aes = FALSE) +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title = element_text(size = rel(2.8), face = "bold", hjust = 0.5, margin = margin(t = 10, b = 10)),
        axis.text.x = element_text(hjust = 0.5, vjust = 1, lineheight = 0.9, margin = margin(6, 0, 6, 0), size = rel(2), colour = "black"),
        axis.text.y = element_text(margin = margin(0, 6, 0, 6), size = rel(2), colour = "black"),
        axis.title.x = element_blank(),
        axis.title.y = element_text(hjust = 0.5, margin = margin(0, 4, 0, 0), size = rel(2.2)),
        axis.ticks = element_line(color = "black", linewidth = 0.5),
        axis.ticks.length = unit(0.25, "cm"),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.background = element_rect(fill = "white", colour = "black", linewidth = 1),
        plot.background  = element_rect(fill = "white", colour = NA)) +
  scale_fill_manual(values = c("#295282", "#745687", "#C16176",
                               "#d9a0ac", "#F8666B", "#faa3a6",
                               "#F4AA82")[1:length(unique(plot_data2$Variable))]) +
  scale_y_continuous(expand = expansion(mult = c(0.001, 0.08))) + 
  labs(y = 'ΔR²', 
       title = 'Paired-bootstrap ΔR² (Full − Base) across SLKB metrics')


