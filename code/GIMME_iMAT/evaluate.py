# =======================================
# Evaluation of gMCS-Net, GIMME and iMAT
# =======================================

"""
Compares the essentiality predictions of gMCS-Net, GIMME and iMAT against
DepMap CRISPR data for the 386 genes of gMCS-Net. A gene is essential in a
cell line if its CRISPR score is <= -0.6.

Predictions:
    - gMCS-Net: out-of-fold predictions (delta, knockout - wild type) of the
      final model (sd5), collected from the test set of each of the 5 folds.
    - GIMME and iMAT: growth ratio (knockout/wild type) from
      run_context_models.m. Ratios are rounded to 9 decimals, because FBA
      returns values such as 0.9999999999999978 for knockouts without effect.
    For all three methods, lower values mean more essential, as in CRISPR.
    Cell lines whose iMAT model cannot grow are excluded for all methods.

Evaluation:
    1. Own cut-off: gMCS-Net predicts essential below -0.682; GIMME and iMAT
       predict lethal if the growth ratio is below 0.01. For each method the
       script reports recall, PPV, specificity, MCC, F1, number of false
       positives, AUROC, AUPRC, Pearson correlation with CRISPR, the
       interaction correlation and the number of genes whose prediction varies
       across cell lines. The interaction correlation is computed after double
       centring (removing gene and cell-line means) both predictions and CRISPR
       scores, so it measures only the cell-line-selective part of
       essentiality (gene x cell line interaction). It also reports the
       agreement between GIMME and iMAT lethal calls.
    2. Same recall: the methods are compared at several fixed recalls (0.70,
       0.742, 0.80, 0.85, 0.90). For each recall, the k pairs (gene, cell line)
       with the lowest score are predicted essential, with k the smallest
       number that reaches that recall (found by binary search). GIMME and iMAT
       predictions are almost binary (ratio 0 or 1), so many pairs share the
       same score at the boundary. In that case, the tied pairs are selected at
       random, and the expected number of true and false positives is computed
       exactly instead of sampling.

Usage:
    python evaluate.py [ROOT]
    ROOT is the gMCS-Net repository (default ../..). It must contain data/
    (cell_index.txt, genes_index.txt, CRISPR.txt, fold_<k>_data.txt) and
    results/cross-validation/sd5/ (test_predictions_delta_fold<k>_seed0.txt).
    GIMME and iMAT results are read from results/ in this folder.
"""
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

# =============================================================================
# Data
# =============================================================================

here = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', '..')
cells = pd.read_csv(f'{root}/data/cell_index.txt', header=None)[0].tolist()
genes = pd.read_csv(f'{root}/data/genes_index.txt', sep='\t', header=None)[0].tolist()
C = pd.DataFrame(np.loadtxt(f'{root}/data/CRISPR.txt'), index=cells, columns=genes)

# ---- gMCS-Net: out-of-fold predictions of the 5 test folds ----
d = pd.concat([pd.read_csv(f'{root}/data/fold_{i}_data.txt', sep='\t').query('group == "Test"').assign(
    pred=np.loadtxt(f'{root}/results/cross-validation/sd5/test_predictions_delta_fold{i}_seed0.txt')) for i in range(1, 6)])
models = {'gMCS-Net': d[d.gene != 'no_gene'].pivot(index='cell_line', columns='gene', values='pred')}

# ---- GIMME and iMAT: growth ratios ----
for m in ('gimme', 'imat'):
    # Rounded: FBA returns ratios such as 0.9999999999999978 for knockouts without effect
    models['GIMME' if m == 'gimme' else 'iMAT'] = pd.read_csv(f'{here}/results/{m}_ratio.csv', index_col=0).T.round(9)

# ---- cell lines whose iMAT model grows ----
wt = pd.read_csv(f'{here}/results/imat_wt.csv', index_col=0).wt_growth
lines = [c for c in cells if wt[c] > 1e-6]
print('cell lines %d (excluded, iMAT model without growth: %d) | genes %d' % (len(lines), len(cells) - len(lines), len(genes)))

# ---- observed essentiality and predicted scores (lower = more essential, as CRISPR) ----
c = C.loc[lines, genes].values
y = (c <= -0.6).ravel()
S = {k: M.loc[lines, genes].values.astype(float) for k, M in models.items()}
print('pairs %d | essential %.3f' % (y.size, y.mean()))


# =============================================================================
# Required functions
# =============================================================================

def dc(a):
    """
    Double centring of a (cell lines x genes) matrix.

    Removes the mean of each gene and of each cell line, keeping only the
    cell-line-selective part of essentiality (gene x cell line interaction).

    Parameters
    ----------
        a: numpy.ndarray
            Matrix of shape (n_cell_lines, n_genes).

    Returns
    -------
        numpy.ndarray
            Double-centred matrix of the same shape.
    """
    return a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()


def metrics(tp, fp):
    """
    Classification metrics from the number of true and false positives.

    Parameters
    ----------
        tp: float
            Number of true positives (may be an expected, non-integer value).
        fp: float
            Number of false positives (may be an expected, non-integer value).

    Returns
    -------
        dict
            recall, PPV, specificity, MCC, F1 and number of false positives (FP).
    """
    P = y.sum(); N = (~y).sum(); fn = P - tp; tn = N - fp
    
    return dict(recall=tp/P, PPV=tp/(tp + fp), specificity=tn/N,
                MCC=(tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
                F1=2 * tp / (2 * tp + fp + fn), FP=fp)


def at_k(s, k):
    """
    Expected true and false positives when the k pairs with the lowest score are predicted essential.

    If several pairs share the score at the boundary, only some of them can be
    selected. They are selected at random, and the expected number of true and
    false positives is computed exactly: each tied pair counts with probability
    q = (pairs still needed) / (tied pairs).

    Parameters
    ----------
        s: numpy.ndarray
            Flattened predicted scores (lower = more essential).
        k: int
            Number of pairs predicted essential.

    Returns
    -------
        tuple of float
            Expected number of true positives and false positives.
    """
    t = np.sort(s)[k-1]; below = s < t; tie = s == t
    q = (k - below.sum()) / tie.sum()
    
    return (below & y).sum() + q * (tie & y).sum(), (below & ~y).sum() + q * (tie & ~y).sum()


def at_recall(s, recall):
    """
    Metrics at a given recall.

    Finds by binary search the smallest k for which the k pairs with the lowest
    score reach the requested recall, and returns the metrics at that k.

    Parameters
    ----------
        s: numpy.ndarray
            Flattened predicted scores (lower = more essential).
        recall: float
            Target recall.

    Returns
    -------
        dict
            Output of metrics() at that recall.
    """
    lo, hi = 1, len(s)
    
    while lo < hi:
        mid = (lo + hi) // 2
        if at_k(s, mid)[0] >= recall * y.sum(): hi = mid
        else: lo = mid + 1
    return metrics(*at_k(s, lo))


# =============================================================================
# Evaluation
# =============================================================================

# ---- each method with its own cut-off ----
print('\n== Own cut-off (gMCS-Net: -0.682; GIMME and iMAT: growth ratio < 0.01)')

rows = {}
for k, s in S.items():
    p = (s < (-0.682 if k == 'gMCS-Net' else 0.01)).ravel()
    r = metrics(float((p & y).sum()), float((p & ~y).sum()))
    r.update(AUROC=roc_auc_score(y, -s.ravel()), AUPRC=average_precision_score(y, -s.ravel()),
             Pearson=np.corrcoef(s.ravel(), c.ravel())[0, 1], interaction=np.corrcoef(dc(s).ravel(), dc(c).ravel())[0, 1],
             variable_genes=int((s.std(0) > 1e-6).sum()))
    rows[k] = r

print(pd.DataFrame(rows).T.round(3).to_string())
print('GIMME-iMAT agreement on lethal calls: %.3f' % ((S['GIMME'] < .01) == (S['iMAT'] < .01)).mean())

# ---- all methods at the same recall ----
print('\n== Same recall')

for rec in (0.70, 0.742, 0.80, 0.85, 0.90):
    print(f'recall {rec}')
    print(pd.DataFrame({k: at_recall(s.ravel(), rec) for k, s in S.items()}).T.round(3).to_string())
