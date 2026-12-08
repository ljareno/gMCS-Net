# ==============================================================================
# Validation of gMCS-Net double-knockout predictions with SLKB
# ==============================================================================
#
# SLKB (Synthetic Lethality Knowledge Base) collects double-knockout CRISPR
# screens and several synthetic-lethality (SL) scores computed from them.
# This script:Reads the SL scores predicted from three versions of the double-knockout feature 
#(paired, mean-replaced and permuted double KO) and compares them with the observed SLKB scores:
#   - bar plot of the uncentered correlation between predicted and observed scores, 
#     per SL score and double-KO version;
#   - paired bootstrap of the difference in uncentered R^2
#     (paired vs mean-replaced, paired vs permuted), shown as violin plots.
#
# Inputs : table of predicted SLKB scores --> SLKB_data_with_same_model_predictions_wide.csv
# Outputs: figures (correlation bar plot and bootstrap violin plots) and the
#          bootstrap summary tables (fig_mean$table, fig_perm$table).
# ==============================================================================


########## Libraries ##########

library(dplyr)
library(tibble)
library(tidyr)
library(readr)
library(tidyverse)
library(ggplot2)
library(stringr)


########## SLKB results ########## 

# Load SLKB_data with the predicted SLKB scores added: for each score, one column per
# double-KO version (<score>_pairedDKO, <score>_meanDKO, <score>_permutedDKO)
SLKB_results <- read_csv('./results/SLKB/SLKB_same_model_predictions_wide.csv')

# SL scores analysed (column name in SLKB and label used in the figures)
metric_info <- tibble(var = c('gemini_score_SL_score_Strong',
                              'horlbeck_score_SL_score',
                              'mageck_score_SL_score',
                              'mageck_score_Z_SL_score',
                              'median_nb_score_SL_score',
                              'median_nb_score_Z_SL_score',
                              'sgrna_derived_nb_score_SL_score'),
                      method = c('GEMINI score',
                                 'Horlbeck score',
                                 'MAGeCK score',
                                 'MAGeCK Z score',
                                 'Median-NB score',
                                 'Median-NB Z score',
                                 'sgRNA-NB score'))

# Maximum characters per line of the wrapped axis labels
width_limit <- 22

# Double-KO versions: column suffix, legend label and colour (order = order in legend and bars)
model_info <- tibble(suffix = c('pairedDKO', 'meanDKO', 'permutedDKO'),
                     label  = c('Paired double KO', 'Mean-replaced double KO', 'Permuted double KO'),
                     colour = c('#19716B', '#E27C64', '#deb74d'))


########## Correlations ########## 

# nccor
# Uncentered correlation coefficient: sum(x*y) / sqrt(sum(x^2) * sum(y^2)).
#
# Args:
#   x, y: numeric vectors of the same length
#   na.rm: if TRUE, pairs where x or y is not finite are removed
#
# Returns:
#   A single numeric value.

nccor <- function(x, y, na.rm = FALSE) {
  stopifnot(length(x) == length(y))
  if (na.rm) {
    ok <- is.finite(x) & is.finite(y)
    x <- x[ok]; y <- y[ok]
  }
  sum(x * y) / sqrt(sum(x^2) * sum(y^2))
}

# One row per SL score x double-KO version
SLKB_nccorr <- expand_grid(metric_info, model_info) %>%
  mutate(pred_col = paste0(var, '_', suffix),
         correlation = map2_dbl(var, pred_col, function(obs, pred) {
           if (!pred %in% names(SLKB_results)) return(NA_real_)   # column missing -> NA
           nccor(SLKB_results[[obs]], SLKB_results[[pred]], na.rm = TRUE)
         }),
         correlation = round(correlation, 3),
         model = factor(label, levels = model_info$label),
         method_wrapped = str_wrap(method, width = width_limit))

# x position of each group of bars
SLKB_nccorr$SLKB_corr_pos <-as.numeric(factor(SLKB_nccorr$method_wrapped)) * 2

# Plot uncentered correlations
ggplot(SLKB_nccorr, aes(x = SLKB_corr_pos, y = correlation, fill = model)) +
  geom_bar(stat = 'identity', position = position_dodge(width = 1.5), width = 1.5, color = NA) +
  theme_minimal() +
  theme(legend.position = 'top',
        legend.title = element_blank(),
        legend.text = element_text(size = rel(1.5), margin = margin(r = 10)),
        legend.key = element_rect(fill = 'transparent', colour = NA),
        axis.text.x = element_text(hjust = 0.5, vjust = 1, lineheight = 0.9, margin = margin(6, 0, 6, 0), size = rel(2), colour = 'black'),
        axis.text.y = element_text(margin = margin(0, 6, 0, 6), size = rel(2), colour = 'black'),
        axis.title.x = element_blank(),
        axis.title.y = element_text(size = rel(2), margin = margin(0, 4, 0, 0)),
        plot.title = element_text(size = rel(2.8), face = 'bold', hjust = 0.5, margin = margin(t = 10, b = 10)),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.background = element_rect(fill = 'white', colour = 'black', linewidth = 1),
        plot.background = element_rect(fill = 'white', colour = NA),
        axis.ticks = element_line(color = 'black', linewidth = 0.5),
        axis.ticks.length = unit(0.25, 'cm')) +
  scale_fill_manual(values = setNames(model_info$colour, model_info$label)) +
  scale_x_continuous(breaks = sort(unique(SLKB_nccorr$SLKB_corr_pos)),
                     labels = levels(factor(SLKB_nccorr$method_wrapped))) +
  scale_y_continuous(expand = expansion(mult = c(0.001, 0.02))) +
  labs(y = 'Uncentered correlation',
       title = 'Correlation between predicted and observed SLKB scores')


########## Bootstrap ##########

#### Required functions ####

# calc_r2
# R^2 of lm(actual ~ 0 + pred) (uncentered, no intercept).
# Closed form, identical to summary(lm(actual ~ 0 + pred))$r.squared but much faster:
# R^2 = (sum(a*p))^2 / (sum(a^2) * sum(p^2))
#
# Args:
#   actual: observed values
#   pred: predicted values
#
# Returns:
#   A single numeric value.
calc_r2 <- function(actual, pred) {
  sum(actual * pred)^2 / (sum(actual^2) * sum(pred^2))
}

# run_paired_bootstrap
# Paired bootstrap of Delta R^2 = R^2(test model) - R^2(reference model) for one
# SL score. Both models are evaluated on the same resampled rows.
#
# Args:
#   data: data frame with the observed score and the predictions
#   target_var: column name of the observed score; predictions are in
#                 <target_var>_<test_suffix> and <target_var>_<ref_suffix>
#   test_suffix: suffix of the test model (e.g. 'pairedDKO')
#   ref_suffix: suffix of the reference model (e.g. 'meanDKO')
#   n_boot: number of bootstrap resamples
#   probs: quantiles for the confidence interval
#
# Returns:
#   A list with the observed R^2 of both models, Delta R^2, one-sided p-value,
#   confidence interval and the bootstrap distribution (Boot_Dist), or NULL if
#   any column is missing.
run_paired_bootstrap <- function(data, target_var, test_suffix, ref_suffix,
                                 n_boot = 20000, probs = c(0.025, 0.975)) {
  
  # Column names for both models
  col_test <- paste0(target_var, '_', test_suffix)
  col_ref <- paste0(target_var, '_', ref_suffix)
  
  # Check required columns exist
  if (!all(c(target_var, col_test, col_ref) %in% names(data))) {
    warning('Missing columns for ', target_var, ' (', test_suffix, ' vs ', ref_suffix, ')')
    return(NULL)
  }
  
  # Select relevant columns and remove rows containing NA
  df_clean <- data %>%
    select(all_of(c(target_var, col_test, col_ref))) %>%
    drop_na()
  
  actual <- df_clean[[target_var]]
  pred_test <- df_clean[[col_test]]
  pred_ref <- df_clean[[col_ref]]
  n <- length(actual)
  
  # Observed R^2 values
  r2_test_obs <- calc_r2(actual, pred_test)
  r2_ref_obs <- calc_r2(actual, pred_ref)
  delta_obs <- r2_test_obs - r2_ref_obs
  
  # Paired bootstrap: same resampled indices for both models
  set.seed(123)
  boot_diffs <- numeric(n_boot)
  for (i in 1:n_boot) {
    idx <- sample.int(n, n, replace = TRUE)
    boot_diffs[i] <- calc_r2(actual[idx], pred_test[idx]) - calc_r2(actual[idx], pred_ref[idx])
  }
  
  # One-sided p-value. H0: Delta <= 0; H1: Delta > 0
  p_value <- mean(boot_diffs <= 0)
  
  # 95% confidence interval
  ci <- quantile(boot_diffs, probs = probs)
  
  list(Variable = target_var,
       Comparison = paste(test_suffix, 'vs', ref_suffix),
       N = n,
       R2_Test = r2_test_obs,
       R2_Ref = r2_ref_obs,
       Delta_R2 = delta_obs,
       P_Value = p_value,
       CI_Lower = unname(ci[1]),
       CI_Upper = unname(ci[2]),
       Boot_Dist = boot_diffs)
}


#### Plot function ####

# Figure labels and one colour per SL score
pretty_labels <- setNames(metric_info$method, metric_info$var)
width_limit <- 22
ordered_levels <- str_wrap(pretty_labels[sort(names(pretty_labels))], width = width_limit)

metric_colours <- setNames(c('#2867A0', '#79509B', '#BC416C',
                             '#CD6D86', '#E34D59', '#E77989',
                             '#E88E59')[seq_along(metric_info$var)], metric_info$var)

# plot_bootstrap
# Violin + box plot of the bootstrap Delta R^2 distributions (one per SL score),
# with significance stars from the one-sided p-value
# (*** p < 0.001, ** p < 0.01, * p < 0.05).
#
# Args:
#   results_list: list of outputs of run_paired_bootstrap (NULLs are dropped)
#   title_expr: plot title (expression)
#
# Returns:
#   A list with the ggplot object (plot) and the summary table sorted by p-value (table).
plot_bootstrap <- function(results_list, title_expr) {
  
  results_list <- compact(results_list)   # drop NULLs (missing columns)
  
  # Summary table with significance labels
  res_df <- results_list %>%
    map_dfr(~discard(.x, names(.x) == 'Boot_Dist')) %>%
    mutate(sig = case_when(P_Value < 0.001 ~ '***',
                           P_Value < 0.01 ~ '**',
                           P_Value < 0.05 ~ '*',
                           TRUE ~ ''))
  
  # Bootstrap distributions
  plot_df <- results_list %>%
    map_dfr(~tibble(Variable = .x$Variable, Delta_R2 = .x$Boot_Dist))
  
  # y-position for significance markers
  sig_df <- plot_df %>%
    group_by(Variable) %>%
    summarise(y_pos = max(Delta_R2) + 0.05 * diff(range(Delta_R2)), .groups = 'drop') %>%
    left_join(res_df %>% select(Variable, sig), by = 'Variable')
  
  # Pretty, wrapped, consistently ordered labels
  add_pretty <- function(df) {
    df %>% mutate(Variable_pretty = factor(str_wrap(pretty_labels[Variable], width = width_limit),
                                           levels = ordered_levels))
  }
  plot_df <- add_pretty(plot_df)
  sig_df <- add_pretty(sig_df)
  
  p <- ggplot(plot_df, aes(x = Variable_pretty, y = Delta_R2, fill = Variable)) +
    geom_violin(alpha = 0.6, trim = FALSE, width = 1.2, color = NA) +
    geom_boxplot(width = 0.18, outlier.shape = NA, alpha = 0.35) +
    geom_hline(yintercept = 0, linetype = 'dashed', color = '#464546') +
    geom_text(data = sig_df, aes(x = Variable_pretty, y = y_pos, label = sig),
              size = 10, vjust = 0, inherit.aes = FALSE) +
    theme_minimal() +
    theme(legend.position = 'none',
          plot.title = element_text(size = rel(2.8), face = 'bold', hjust = 0.5, margin = margin(t = 10, b = 10)),
          axis.text.x = element_text(hjust = 0.5, vjust = 1, lineheight = 0.9, margin = margin(6, 0, 6, 0), size = rel(2), colour = 'black'),
          axis.text.y = element_text(margin = margin(0, 6, 0, 6), size = rel(2), colour = 'black'),
          axis.title.x = element_blank(),
          axis.title.y = element_text(hjust = 0.5, margin = margin(0, 4, 0, 0), size = rel(2.2)),
          axis.ticks = element_line(color = 'black', linewidth = 0.5),
          axis.ticks.length = unit(0.25, 'cm'),
          panel.grid.major = element_blank(),
          panel.grid.minor = element_blank(),
          panel.background = element_rect(fill = 'white', colour = 'black', linewidth = 1),
          plot.background = element_rect(fill = 'white', colour = NA)) +
    scale_fill_manual(values = metric_colours) +
    scale_y_continuous(expand = expansion(mult = c(0.001, 0.08))) +
    labs(y = expression(Delta * R^2), title = title_expr)
  
  list(plot = p, table = res_df %>% arrange(P_Value))
}


#### Analysis ####

target_vars <- metric_info$var

# 1) pairedDKO vs meanDKO
boot_paired_vs_mean <- map(target_vars, ~run_paired_bootstrap(SLKB_results, .x,
                                                              test_suffix = 'pairedDKO',
                                                              ref_suffix = 'meanDKO'))

# 2) pairedDKO vs permutedDKO
boot_paired_vs_perm <- map(target_vars, ~run_paired_bootstrap(SLKB_results, .x,
                                                              test_suffix = 'pairedDKO',
                                                              ref_suffix = 'permutedDKO'))


#### Visualization ####
fig_mean <- plot_bootstrap(boot_paired_vs_mean,
                           expression('Paired-bootstrap ' * Delta * R^2 * ' (Paired double KO vs Mean-replaced double KO)'))

fig_perm <- plot_bootstrap(boot_paired_vs_perm,
                           expression('Paired-bootstrap ' * Delta * R^2 * ' (Paired double KO vs Permuted double KO)'))

fig_mean$plot
fig_perm$plot
