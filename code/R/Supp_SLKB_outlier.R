# ==============================================================================
# Influence of a single observation on the MAGeCK Z score results
# ==============================================================================
#
# The paired-bootstrap distribution of Delta R^2 for MAGeCK Z score is bimodal
# (Fig. 2b and Supplementary Fig. S3). This is caused by a single observation
# (HMGCS1-HMGCS2 in GI1, ACH-000756), whose measured HMGCS1 essentiality lies
# outside the range of the remaining observations, so the MultKAN fitted for
# MAGeCK Z extrapolates to extreme predictions in the three conditions.
#
# Input: table of SLKB scores with out-of-fold predictions (CSV read below).
# Output: table_outlier: NCC, R^2, paired-bootstrap Delta R^2, 95% CI and
#         one-sided P-value for MAGeCK Z score, with all observations and
#         excluding this observation (Supplementary Table S6).
# ==============================================================================


########## Libraries ##########

library(dplyr)
library(tidyr)
library(readr)
library(purrr)


########## Data ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
SLKB_results <- read_csv('./results/SLKB/SLKB_same_model_predictions_wide.csv')

target_var <- 'mageck_score_Z_SL_score'
outlier <- which(SLKB_results$gene1_symbol == 'HMGCS1' &
                 SLKB_results$gene2_symbol == 'HMGCS2' &
                 SLKB_results$cell_line_DepMap == 'ACH-000756')

# Observed score and predictions of the outlying observation
SLKB_results[outlier, c('gene1_symbol', 'gene2_symbol', 'cell_line_DepMap', 'ess_g1_real', target_var,
                        paste0(target_var, c('_pairedDKO', '_meanDKO', '_permutedDKO')))]

# Range of the measured essentialities in the remaining observations
range(SLKB_results$ess_g1_real[-outlier], na.rm = TRUE)
range(SLKB_results$ess_g2_real, na.rm = TRUE)


########## Functions (as in SLKB.R) ##########

# Uncentered correlation coefficient
nccor <- function(x, y) {
  ok <- is.finite(x) & is.finite(y)
  x <- x[ok]; y <- y[ok]
  sum(x * y) / sqrt(sum(x^2) * sum(y^2))
}

# Uncentered R^2 of lm(actual ~ 0 + pred)
calc_r2 <- function(actual, pred) {
  sum(actual * pred)^2 / (sum(actual^2) * sum(pred^2))
}

# Paired bootstrap: Delta R^2 = R^2(paired) - R^2(reference)
run_paired_bootstrap <- function(data, target_var, test_suffix, ref_suffix,
                                 n_boot = 20000, probs = c(0.025, 0.975)) {

  col_test <- paste0(target_var, '_', test_suffix)
  col_ref <- paste0(target_var, '_', ref_suffix)

  df_clean <- data %>%
    select(all_of(c(target_var, col_test, col_ref))) %>%
    drop_na()

  actual <- df_clean[[target_var]]
  pred_test <- df_clean[[col_test]]
  pred_ref <- df_clean[[col_ref]]
  n <- length(actual)

  # Same resampled indices for both models
  set.seed(123)
  boot_diffs <- numeric(n_boot)
  for (i in 1:n_boot) {
    idx <- sample.int(n, n, replace = TRUE)
    boot_diffs[i] <- calc_r2(actual[idx], pred_test[idx]) - calc_r2(actual[idx], pred_ref[idx])
  }
  ci <- quantile(boot_diffs, probs = probs)

  tibble(N = n,
         NCC_paired = nccor(actual, pred_test),
         NCC_ref = nccor(actual, pred_ref),
         R2_paired = calc_r2(actual, pred_test),
         R2_ref = calc_r2(actual, pred_ref),
         Delta_R2 = R2_paired - R2_ref,
         CI_lower = unname(ci[1]),
         CI_upper = unname(ci[2]),
         P_value = mean(boot_diffs <= 0))
}


########## MAGeCK Z score with and without the outlying observation ##########

datasets <- list('All observations' = SLKB_results,
                 'Excluding outlier' = SLKB_results[-outlier, ])

comparisons <- c('Paired vs Mean-replaced' = 'meanDKO',
                 'Paired vs Permuted' = 'permutedDKO')

table_outlier <- expand_grid(Comparison = names(comparisons), Data = names(datasets)) %>%
  mutate(res = map2(Comparison, Data, ~run_paired_bootstrap(datasets[[.y]], target_var,
                                                            test_suffix = 'pairedDKO',
                                                            ref_suffix  = comparisons[[.x]]))) %>%
  unnest(res)

print(as.data.frame(table_outlier), digits = 3)
