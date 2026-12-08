# ==============================================================================
# SLKB score residuals by the order of the smallest gMCS shared by the gene pair
# ==============================================================================
#
# For every SLKB gene pair and cell line, the residual (observed SL score minus
# out-of-fold predicted SL score) is computed for the three versions of the
# double-knockout feature (paired, mean-replaced and permuted double KO).
# Residuals are grouped by the order of the smallest gMCS that contains both
# genes (2, 3, 4, or none = 0).
#
# Input: table of SLKB scores with out-of-fold predictions and the order of the
#         smallest shared gMCS of each pair (CSV read below).
# Output: - box plots of the residuals per SL score, gMCS order and double-KO version;
#         - table_p: median residual per gene pair and Mann-Whitney P-value of
#           each gMCS order against pairs without a shared gMCS;
#         - table_supp: the same results formatted as a supplementary table,
#           'median residual (P)' per SL score, gMCS order and double-KO version.
# ==============================================================================


########## Libraries ##########

library(readr)
library(ggplot2)
library(dplyr)
library(tidyr)


########## Data ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
preds_gmcs_order <- read_csv('./results/SLKB/same_model_predictions_with_gmcs_order.csv')

# Labels of the 7 SLKB scores analysed (sgRNA-B is excluded, as in the rest of the paper)
names_score <- c('gemini_score_SL_score_Strong' = 'GEMINI score',
                 'horlbeck_score_SL_score' = 'Horlbeck score',
                 'mageck_score_SL_score' = 'MAGeCK score',
                 'mageck_score_Z_SL_score' = 'MAGeCK Z score',
                 'median_nb_score_SL_score' = 'Median-NB score',
                 'median_nb_score_Z_SL_score' = 'Median-NB Z score',
                 'sgrna_derived_nb_score_SL_score' = 'sgRNA-NB score')

sl <- preds_gmcs_order[preds_gmcs_order$Target %in% names(names_score),]

# Number of observations per gMCS order (the same for the 7 scores), used in the x-axis labels
n_order <- table(sl$gmcs_order[sl$Target == 'mageck_score_SL_score'])
tags <- c('0' = paste0('None\n(n = ', n_order['0'], ')'),
          '4' = paste0('4\n(n = ', n_order['4'], ')'),
          '3' = paste0('3\n(n = ', n_order['3'], ')'),
          '2' = paste0('2\n(n = ', n_order['2'], ')'))


########## Residuals by gMCS order ##########

#### Residuals ####

# Residual = observed score - predicted score, for the three double-KO versions (long format)
sl_long <- sl %>%
  mutate(res_paired = Observed_SL - OOF_same_model_real_doubKO,
         res_mean = Observed_SL - OOF_same_model_mean_doubKO,
         res_permuted = Observed_SL - OOF_permuted_doubKO_mean) %>%
  select(Target, gmcs_order, res_paired, res_mean, res_permuted) %>%
  pivot_longer(cols = c(res_paired, res_mean, res_permuted),
               names_to = 'KO_type',
               values_to = 'residual') %>%
  mutate(KO_type = factor(KO_type,
                          levels = c('res_paired', 'res_mean', 'res_permuted'),
                          labels = c('Paired double KO',
                                     'Mean-replaced double KO',
                                     'Permuted double KO')),
         gmcs_order = factor(gmcs_order, levels = c(0, 4, 3, 2), labels = tags),
         Target = factor(names_score[Target], levels = names_score))

# Box statistics (quartiles and whiskers at 1.5 IQR) computed manually so that the
# y-axis of each panel fits the boxes and not the outliers
order_df <- sl_long %>%
  group_by(Target, gmcs_order, KO_type) %>%
  summarise(q1 = quantile(residual, 0.25),
            median_box = median(residual),
            q3 = quantile(residual, 0.75),
            tag_inf = min(residual[residual >= q1 - 1.5 * (q3 - q1)]),
            tag_sup = max(residual[residual <= q3 + 1.5 * (q3 - q1)]),
            .groups = 'drop')


#### Plot ####

ggplot(order_df) + aes(x = gmcs_order, fill = KO_type) +
  geom_hline(yintercept = 0, linetype = 'dashed', linewidth = 0.5) +
  geom_boxplot(aes(ymin = tag_inf, lower = q1, middle = median_box, upper = q3, ymax = tag_sup),
               stat = 'identity', width = 0.7, position = position_dodge(width = 0.8),
               linewidth = 0.5, color = 'black', key_glyph = 'rect') +
  facet_wrap(~ Target, ncol = 2, scales = 'free_y') +
  theme_minimal() +
  theme(legend.position = 'top',
        legend.title = element_blank(),
        legend.text = element_text(size = rel(1.5), margin = margin(l = 4, r = 10)),
        legend.key = element_rect(fill = 'transparent', colour = NA),
        plot.title = element_text(size = rel(2.4), face = 'bold', hjust = 0.5, margin = margin(t = 10, b = 10)),
        strip.text = element_text(size = rel(1.6), face = 'bold'),
        axis.text.x = element_text(hjust = 0.5, vjust = 1, lineheight = 0.9, margin = margin(6, 0, 6, 0), size = rel(1.4), colour = 'black'),
        axis.text.y = element_text(margin = margin(0, 6, 0, 6), size = rel(1.4), colour = 'black'),
        axis.title.x = element_text(size = rel(1.8), margin = margin(4, 0, 0, 0)),
        axis.title.y = element_text(size = rel(1.8), margin = margin(0, 4, 0, 0)),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank(),
        panel.background = element_rect(fill = 'white', colour = 'black', linewidth = 1),
        plot.background = element_rect(fill = 'white', colour = NA),
        axis.ticks = element_line(color = 'black', linewidth = 0.5),
        axis.ticks.length = unit(0.25, 'cm')) +
  scale_fill_manual(values = c('Paired double KO' = '#19716B',
                               'Mean-replaced double KO' = '#E27C64',
                               'Permuted double KO' = '#deb74d')) +
  labs(x = 'Smallest gMCS shared by the gene pair',
       y = 'SL score residual (observed - predicted)',
       fill = NULL,
       title = 'SL score residuals by smallest shared gMCS')


########## P-values per gene pair ##########

# Residual of each observation, with a gene-pair identifier (genes in alphabetical order)
residuals <- sl %>%
  mutate(par = paste(pmin(gene1_symbol, gene2_symbol), pmax(gene1_symbol, gene2_symbol)),
         Paired = Observed_SL - OOF_same_model_real_doubKO,
         Mean = Observed_SL - OOF_same_model_mean_doubKO,
         Permuted = Observed_SL - OOF_permuted_doubKO_mean) %>%
  select(Target, par, gmcs_order, Paired, Mean, Permuted)

# The same pair appears in several cell lines: residuals are averaged per pair so that
# repeated observations are not counted as independent (one column per double-KO version)
residuals_par <- residuals %>%
  filter(gmcs_order != 0) %>%
  group_by(Target, gmcs_order, par) %>%
  summarise(across(c(Paired, Mean, Permuted), mean), .groups = 'drop')

# For each SL score and gMCS order, the absolute residual (distance to zero) of each gene pair
# with the paired double KO is compared with that of the same pair with the mean-replaced or
# permuted double KO (one-sided paired Wilcoxon signed-rank test; H1: the paired double KO
# brings the residual closer to zero)
table_p <- residuals_par %>%
  group_by(Target, gmcs_order) %>%
  summarise(n_pairs = n(),
            median_Paired = median(Paired),
            median_Mean = median(Mean),
            median_Permuted = median(Permuted),
            p_Mean = signif(wilcox.test(abs(Paired), abs(Mean), paired = TRUE,
                                        alternative = 'less')$p.value, 2),
            p_Permuted = signif(wilcox.test(abs(Paired), abs(Permuted), paired = TRUE,
                                            alternative = 'less')$p.value, 2),
            .groups = 'drop') %>%
  mutate(Target = factor(names_score[Target], levels = names_score)) %>%
  arrange(Target, desc(gmcs_order))


########## Supplementary table ##########

# Median residual per SL score, gMCS order and double-KO version; for the mean-replaced and
# permuted double KO, the P-value of the comparison with the paired double KO is shown in parentheses

# format_p
# Formats P-values: two decimals if P >= 0.01, otherwise scientific notation with
# superscript exponent (e.g. 6.3?10??????).
#
# Args:
#   p: numeric vector of P-values
#
# Returns:
#   Character vector of formatted P-values.

format_p <- function(p) {
  # Superscript characters for the exponent (minus sign and digits 0-9)
  sup <- c("-" = "\u207B", "0" = "\u2070", "1" = "\u00B9", "2" = "\u00B2", "3" = "\u00B3",
           "4" = "\u2074", "5" = "\u2075", "6" = "\u2076", "7" = "\u2077", "8" = "\u2078", "9" = "\u2079")
  sapply(p, function(x) {
    if (x >= 0.01) return(sprintf("%.2f", x))
    sci <- sprintf("%.1e", x)
    mantissa <- sub("e.*", "", sci)
    exponent <- as.character(as.integer(sub(".*e", "", sci)))
    superscript <- paste(sup[strsplit(exponent, "")[[1]]], collapse = "")
    paste0(mantissa, "\u00B7", "10", superscript)
  })
}

# Median residual with a typographic minus sign
format_median <- function(x) sub("-", "\u2212", sprintf("%.2f", x))

# One row per SL score and gMCS order; one column per double-KO version
table_supp <- table_p %>%
  transmute(Score = Target,
            `Smallest shared gMCS` = gmcs_order,
            Pairs = n_pairs,
            `Paired double KO` = format_median(median_Paired),
            `Mean-replaced double KO` = paste0(format_median(median_Mean), " (", format_p(p_Mean), ")"),
            `Permuted double KO` = paste0(format_median(median_Permuted), " (", format_p(p_Permuted), ")"))

