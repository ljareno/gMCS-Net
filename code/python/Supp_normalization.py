# --- Selection of genes of interest ---
import numpy as np
import pandas as pd
from scipy.stats import skew


# expression: DataFrame with rows = samples, columns = genes (log2(TPM + 1))

# Robust MAD (Median Absolute Deviation) function
def mad(x):
    med = np.median(x)
    return np.median(np.abs(x - med))

# Compute gene-wise medians and MADs
gene_medians = expression.median(axis=0)
gene_mads = expression.apply(mad, axis=0)

# 1) "Typical" gene: median closest to the global median (50th percentile
typical = (gene_medians - gene_medians.median()).abs().sort_values().index[0]

# 2) Gene with strong outliers: highest absolute skewness
skews = expression.apply(skew, axis=0)
outlier_gene = skews.abs().sort_values(ascending=False).index[0]

# 3) Low-variability gene: smallest MAD (skip the absolute minimum to avoid constants)
low_var_gene = gene_mads.sort_values().index[1]

genes = [typical, outlier_gene, low_var_gene]
sub = expression[genes].copy()


# =========================
# Normalization
# =========================

# =========================
# 1) Compute per-sample medians across ALL genes
# =========================

sample_medians = expression.median(axis=1).values
sorted_sample_medians = np.sort(sample_medians)

def rank_map_to_sample_medians(series, sorted_medians):
    ranks = series.rank(method="first").astype(int) - 1
    mapped = pd.Series(sorted_medians, index=range(len(sorted_medians))).loc[ranks].values
    return pd.Series(mapped, index=series.index), ranks

rank_mapped = pd.DataFrame(index=sub.index)
ranks_store = pd.DataFrame(index=sub.index)
for g in genes:
    mapped, ranks = rank_map_to_sample_medians(sub[g], sorted_sample_medians)
    rank_mapped[g] = mapped
    ranks_store[g] = ranks

# =========================
# 2) Gene-wise centering by median and scaling by MAD
# =========================

gene_medians_rm = rank_mapped.median(axis=0)
gene_mads_rm = rank_mapped.apply(mad, axis=0)
normalized = (rank_mapped - gene_medians_rm) / gene_mads_rm


# =========================
# Figures
# =========================

import matplotlib.pyplot as plt

def style_boxplot(ax):
    ax.grid(True, alpha=0.3)
    for spine in ax.spines.values():
        spine.set_alpha(0.3)

def customize_boxes(box_dict):

    for patch in box_dict['boxes']:
        patch.set_edgecolor("black")
        patch.set_facecolor("white")

    for median in box_dict['medians']:
        median.set_color("black")

    for whisker in box_dict['whiskers']:
        whisker.set_color("black")
    for cap in box_dict['caps']:
        cap.set_color("black")

    for fl in box_dict.get('fliers', []):
        fl.set(marker='o', color='black', alpha=0.5)

symbol_labels = ["SEH1L", "GYS2", "NMRK2"]

# Panel 1: Raw
fig1, ax1 = plt.subplots(figsize=(6, 5))
box1 = sub.boxplot(ax=ax1, patch_artist=True, return_type='dict')
customize_boxes(box1)
style_boxplot(ax1)
ax1.set_title("Raw expression (selected genes)")
ax1.set_ylabel("Expression")
ax1.set_xticklabels(symbol_labels, rotation=0) 
fig1.tight_layout()
fig1.savefig("Supplementary_Figure_X_raw.png", dpi=600, bbox_inches="tight")

# Panel 2: Normalized
fig2, ax2 = plt.subplots(figsize=(6, 5))
box2 = normalized.boxplot(ax=ax2, patch_artist=True, return_type='dict')
customize_boxes(box2)
style_boxplot(ax2)
ax2.set_title("Normalized expression (rank + MAD)")
ax2.set_ylabel("Normalized value")
ax2.set_xticklabels(symbol_labels, rotation=0) 
fig2.tight_layout()
fig2.savefig("Supplementary_Figure_X_normalized.png", dpi=600, bbox_inches="tight")

plt.show()


