# =================================================
# Double-knockout predictions on the SLKB dataset
# =================================================
 
"""
Generates double-knockout essentiality predictions for gene pairs in the SLKB dataset.
 
For each (cell line, gene1, gene2) triplet, the model trained on the fold whose test
split contains that cell line is used, ensuring that the cell line was never seen
during training. Predictions are reported as wild-type-corrected scores: the
double-knockout prediction minus the unperturbed prediction for the same cell line.
 
INPUT
-----
SLKB table (--slkb, default data/SLKB_data.csv)
    Gene pairs from the Synthetic Lethality Knowledge Base (double-knockout CRISPR
    screens), mapped to DepMap cell lines and Ensembl gene IDs by code/R/SLKB.R
    (which also writes data/SLKB_filtered.csv with the same required columns).
    Required columns: gene1_ensembl, gene2_ensembl, cell_line_DepMap.
Fold data in data/ (genes_index.txt, cell_index.txt, fold_{1..5}_data.txt and the
files read by CVData).
 
OUTPUT
------
A CSV file with the SLKB columns plus fold (the fold whose test split contains the
cell line) and doub_KO, the wild-type-corrected double-knockout prediction for each
pair. Only pairs whose two genes and cell line are in the model's index are kept. The output path
is set via --output (default: double_ko_predictions.csv next to this
script). The name of the prediction column can be changed by editing the
pairs["doub_KO"] assignment in main().
 
CHECKPOINTS
-----------
One checkpoint per fold is loaded from
{checkpoint-dir}/gMCS_Net_fold{fold}_seed{seed}.pt, where --checkpoint-dir
defaults to {REPO}/results/cross-validation.
 
EXAMPLE
-------
    python doble_ko_SLKB.py --seed 0 --checkpoint-dir ../../results/cross-validation/sd5 --output ../../results/SLKB/doble_ko_SLKB_predicciones.csv
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from data_cv import CVData
from neural_network import gMCS_Net

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("GMCS_REPO", os.path.dirname(os.path.dirname(HERE)))
# Make data_cv and neural_network importable when the script is run from another directory
sys.path.insert(0, os.path.join(REPO, "code", "python"))

# Data directory (expression, CRISPR, gMCSs, indices and fold files)
D = os.path.join(REPO, "data")
# Path of the filtered SLKB table written by SLKB.R (the file actually read is set by --slkb)
SLKB = os.path.join(D, "SLKB_filtered.csv")


def double_ko(net, expr, cells, g1, g2, chunk=256):
    """
    Predict wild-type-corrected essentiality for a list of double-knockout profiles.
 
    For each sample, the model's knockout shift (net.shift) is subtracted from both gene positions in
    the normalised expression profile to simulate silencing of both genes. The
    prediction is then corrected by subtracting the model's prediction on the
    unperturbed profile of the same cell line, so the output reflects the
    selective effect of the double knockout rather than the baseline essentiality
    level of that cell line.
 
    Samples are processed in batches of chunk to limit GPU memory usage.
 
    Parameters
    ----------
        net: gMCS_Net
            Trained model. Will be set to eval mode inside this function.
        expr: torch.Tensor
            Normalised expression matrix of shape (n_cell_lines, n_genes), on the same device as net.
        cells: torch.LongTensor
            Row indices into expr for each sample (one per pair).
        g1: torch.LongTensor
            Column indices of the first knocked-out gene, one per sample.
        g2: torch.LongTensor
            Column indices of the second knocked-out gene, one per sample.
        chunk: int
            Number of samples processed per batch. Default is 256.
 
    Returns
    -------
        numpy.ndarray
            Wild-type-corrected double-knockout predictions, one value per sample.
    """
    
    out = np.empty(len(cells))
    net.eval()
    with torch.no_grad():
        for s in range(0, len(cells), chunk):
            cs = cells[s:s + chunk]
            a = g1[s:s + chunk]
            b = g2[s:s + chunk]
 
            # Build the double-knockout expression profile
            x = expr[cs].clone()
            row = torch.arange(len(cs), device=x.device)
            x[row, a] -= net.shift
            x[row, b] -= net.shift
 
            # Wild-type-correct the prediction
            pred = net(x).view(-1) - net(expr[cs]).view(-1)
            out[s:s + chunk] = pred.cpu().numpy()
    return out


def load_model(fold, seed, data, device, checkpoint_dir):
    """
    Load a trained gMCS-Net checkpoint for a given fold and seed.
 
    The checkpoint is expected at
    {checkpoint_dir}/gMCS_Net_fold{fold}_seed{seed}.pt. The model is
    reconstructed entirely from the configuration stored inside the checkpoint.
 
    Parameters
    ----------
        fold: int
            Cross-validation fold index (1–5).
        seed: int
            Random seed that identifies the checkpoint (must match the seed used in train.py).
        data: CVData
            Data container for the fold; provides connectivity structures, gene and
            gMCS index tables, and the expression threshold for bias initialisation.
        device: torch.device
            Device to load the model onto.
        checkpoint_dir: str
            Directory containing the checkpoint files written by train.py.
 
    Returns
    -------
        gMCS_Net
            Model with weights loaded from the checkpoint, ready for inference.
    """
    
    # Checkpoint location
    path = os.path.join(checkpoint_dir, "gMCS_Net_fold%d_seed%d.pt" % (fold, seed))
    
    if not os.path.exists(path):
        sys.exit("missing checkpoint: %s" % path)
 
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    net = gMCS_Net(data.connections, data.genes_ind, data.gMCS_index, data.threshold,
                   c["w_genes"], c["w_gmcs"], c["T"],
                   criterion=c["criterion"], device=None,
                   mlp_hidden=c["mlp_hidden"], mlp_dropout=c["mlp_dropout"],
                   lam=c["lam"], delta_training=c["delta"], 
                   shift=c.get("shift", 5.0)).to(device)
    net.device = device
    net.load_state_dict(ck["state_dict"])
    return net


def main():
    """
    Read the SLKB pairs, assign each pair to the fold whose test split contains its
    cell line, predict the double knockouts with that fold's model and write the CSV.
    """

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed identifying which checkpoint to load for each fold; must match the seed used in train.py (default: 0)")
    ap.add_argument("--output", default=os.path.join(HERE, "double_ko_predictions.csv"),
                    help="path for the output CSV file (default: double_ko_predictions.csv next to this script)")
    ap.add_argument("--chunk", type=int, default=256,
                    help="number of samples processed per batch in double_ko(); reduce if GPU memory is limited (default: 256)")
    ap.add_argument("--checkpoint-dir", default=os.path.join(REPO, "results", "cross-validation"),
                    help="directory containing gMCS_Net_fold{fold}_seed{seed}.pt")
    ap.add_argument("--slkb", default=os.path.join(D, "SLKB_data.csv"),
                    help="CSV with columns gene1_ensembl, gene2_ensembl, cell_line_DepMap")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ---- load SLKB pairs and gene / cell-line indices ----
    pairs = pd.read_csv(args.slkb)
    gene_index = pd.read_csv(os.path.join(D, "genes_index.txt"), sep="\t", header=None)
    cell_names = pd.read_csv(os.path.join(D, "cell_index.txt"), sep="\t", header=None)[0].values
    idx_g = {e: i for i, e in enumerate(gene_index.iloc[:, 0].values)}
    idx_c = {c: i for i, c in enumerate(cell_names)}
    
    # Keep only pairs where both genes and the cell line are in the model's index
    valid = (pairs.gene1_ensembl.isin(idx_g) &
             pairs.gene2_ensembl.isin(idx_g) &
             pairs.cell_line_DepMap.isin(idx_c))
    pairs = pairs[valid].reset_index(drop=True)
    print("usable pairs: %d (both genes indexed, cell line known)" % len(pairs))
    
    # ---- assign each cell line to its test fold ----
    # Each cell line belongs to the test split of exactly one fold; only that
    # fold's model is used for prediction, as it never saw the cell line during training.
    fold_of = {}
    for f in (1, 2, 3, 4, 5):
        split = pd.read_csv(os.path.join(D, "fold_%d_data.txt" % f), sep="\t")
        split = split[(split.group == "Test") & (split.gene != "no_gene")]
        for c in split.cell_line.unique():
            fold_of[c] = f
    pairs["fold"] = pairs.cell_line_DepMap.map(fold_of)
    print("cell lines per fold:", pairs.groupby("fold").cell_line_DepMap.nunique().to_dict())
    
    # ---- run predictions fold by fold ----
    # Pairs whose cell line is not in any test split keep NaN
    predictions = np.full(len(pairs), np.nan)
    for f in sorted(pairs.fold.dropna().unique()):
        f = int(f)
        mask = (pairs.fold == f).values
        data = CVData(D, f, device)
        cells = torch.tensor([idx_c[c] for c in pairs.cell_line_DepMap[mask]], device=device)
        g1 = torch.tensor([idx_g[e] for e in pairs.gene1_ensembl[mask]], device=device)
        g2 = torch.tensor([idx_g[e] for e in pairs.gene2_ensembl[mask]], device=device)
        net = load_model(f, args.seed, data, device, args.checkpoint_dir)
        # double_ko is called with its default chunk size (256)
        predictions[mask] = double_ko(net, data.expression, cells, g1, g2)
        print("  fold %d: %d pairs" % (f, mask.sum()))
        
    pairs["doub_KO"] = predictions
 
    pairs.to_csv(args.output, index=False)
    print("saved: %s" % args.output)


if __name__ == "__main__":
    main()
