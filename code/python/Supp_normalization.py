# ================================
# Expression normalisation figure
# ================================

"""
Supplementary figure showing the expression of three example genes across all cell lines
before and after the normalisation used by gMCS-Net.

The normalisation is not reimplemented here: _normalize_expression is imported from
data_cv.py, so the figure shows exactly the input the model receives. Each cell line is
rank-normalised to a reference distribution (per-gene medians) and then centred and scaled
per cell line (median/MAD).

Example genes:
    SEH1L: typical profile, moderate variability
    GYS2: skewed distribution with extreme values
    NMRK2: low variability

Inputs (in ./data):
    genes_index.txt, cell_index.txt, Expression.txt (log2(TPM+1), cell lines x genes)

Outputs (in the working directory, i.e. the gMCS-Net folder):
    Supplementary_Figure_S4_raw.png: boxplots of the raw expression
    Supplementary_Figure_S4_normalized.png: boxplots of the normalised expression
It also prints the range of the per-cell-line and per-gene medians after normalisation.

Usage (from the gMCS-Net folder):
    python code/python/Supp_normalization.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_cv import _normalize_expression


# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
path_data = './data'


# ---- load data (same files as in data_cv.CVData) ----
genes_index = pd.read_csv(os.path.join(path_data, 'genes_index.txt'), sep='\t', header=None)
cells_index = pd.read_csv(os.path.join(path_data, 'cell_index.txt'), sep='\t', header=None)
expression = pd.read_csv(os.path.join(path_data, 'Expression.txt'), sep=r'\s+', header=None) # log2(TPM+1)

expression.index = cells_index[0].values
expression.columns = genes_index.iloc[:, 1].values # gene SYMBOL, to select genes by name


# ---- normalisation used by gMCS-Net ----
normalized = pd.DataFrame(_normalize_expression(expression),
                          index=expression.index, columns=expression.columns)

# Sanity check: after normalisation every cell line has median 0, whereas genes do not
print("Median per cell line (min, max):",
      round(normalized.median(axis=1).min(), 3), round(normalized.median(axis=1).max(), 3))
print("Median per gene (min, max):",
      round(normalized.median(axis=0).min(), 3), round(normalized.median(axis=0).max(), 3))

symbol_labels = ["SEH1L", "GYS2", "NMRK2"]
sub_raw = expression[symbol_labels]
sub_norm = normalized[symbol_labels]

print("\nMedian of each example gene (raw / normalized):")
print(pd.DataFrame({'raw': sub_raw.median(), 'normalized': sub_norm.median()}).round(2))


# ---- figures ----
def style_boxplot(ax):
    """
    Add a light grid and make the axes frame semi-transparent.

    Parameters
    ----------
        ax: matplotlib.axes.Axes
            Axes containing the boxplot.
    """
    ax.grid(True, alpha=0.3)
    for spine in ax.spines.values():
        spine.set_alpha(0.3)

def customize_boxes(box_dict):
    """
    Draw the boxplot in black and white (white boxes, black lines and outliers).

    Parameters
    ----------
        box_dict: dict
            Dictionary of artists returned by DataFrame.boxplot(return_type='dict').
    """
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

# Panel 1: raw expression
fig1, ax1 = plt.subplots(figsize=(6, 5))
box1 = sub_raw.boxplot(ax=ax1, patch_artist=True, return_type='dict')
customize_boxes(box1)
style_boxplot(ax1)
ax1.set_title("Raw expression (selected genes)")
ax1.set_ylabel("Expression (log2(TPM+1))")
fig1.tight_layout()
fig1.savefig("Supplementary_Figure_S4_raw.png", dpi=600, bbox_inches="tight")

# Panel 2: normalised expression
fig2, ax2 = plt.subplots(figsize=(6, 5))
box2 = sub_norm.boxplot(ax=ax2, patch_artist=True, return_type='dict')
customize_boxes(box2)
style_boxplot(ax2)
ax2.set_title("Normalized expression (gMCS-Net)")
ax2.set_ylabel("Normalized value")
fig2.tight_layout()
fig2.savefig("Supplementary_Figure_S4_normalized.png", dpi=600, bbox_inches="tight")

plt.show()
