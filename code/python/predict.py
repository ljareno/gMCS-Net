# ====================================
# Prediction entry point for gMCS-Net
# ====================================
 
"""
Generates test-set predictions for a trained gMCS-Net model.
 
OUTPUT FILES
------------
Two prediction files are written per fold to --output:
 
* test_predictions_fold{fold}_seed{seed}.txt
      Raw knockout predictions in fold-file row order, formatted as %.5e.
* test_predictions_delta_fold{fold}_seed{seed}.txt
      Wild-type-corrected predictions: knockout prediction minus the unperturbed
      prediction for the same cell line. Use this file for all quantitative
      analyses (per-gene correlations, rankings). When the model is trained with
      delta_training=True, only the corrected predictions are on an
      identifiable scale; the raw file is written for format compatibility only.
 
To change the output file names, edit raw_file and delta_file inside predict().
 
ROW ORDER
---------
fold_x_data.txt lists, for every cell line in cell_index.txt order,
its knockout rows in genes_index.txt order, followed by one no_gene row
per cell line. Output files follow that order restricted to the test split,
including the no_gene rows (wild-type predictions).
CVData.test_row_order recovers this order.
 
EXAMPLES
--------
    # predictions for fold 1, seed 0 (checkpoint found automatically)
    python predict.py --fold 1 --seed 0
 
    # explicit checkpoint path
    python predict.py --fold 1 --checkpoint path/to/model.pt
"""

import argparse
import os
import sys
import numpy as np
import torch
from data_cv import CVData
from neural_network import gMCS_Net

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def raw_predictions(model, data, chunk):
    """
    Compute knockout and wild-type predictions for the test split.
 
    The prediction grid is built in gene-wise blocks of chunk genes to bound
    peak memory. Each block calls model.predict_grid with delta=False so
    that the raw (uncorrected) knockout predictions are returned, allowing the
    wild-type correction to be applied afterwards in in_fold_order.
 
    The unperturbed (wild-type) expression of every test cell line is also
    evaluated in a single forward pass to serve as the correction baseline.
 
    Parameters
    ----------
        model: gMCS_Net
            Trained model. Will be set to eval mode inside this function.
        data: CVData
            Data container for the current fold. Provides expression, test_cells, and all_genes().
        chunk: int
            Number of genes evaluated per block. Reduce if GPU memory is limited.
 
    Returns
    -------
        grid: torch.Tensor
            Raw knockout predictions of shape (n_genes, n_test_cells).
        wild_type: torch.Tensor
            Unperturbed predictions of shape (n_test_cells,).
    """

    model.eval()
    with torch.no_grad():
        all_genes = data.all_genes()
        blocks = [model.predict_grid(data.expression, data.test_cells,
                                     all_genes[i:i + chunk], delta=False)
                  for i in range(0, len(all_genes), chunk)]
        grid = torch.cat(blocks, dim=0)
        wild_type = model(data.expression[data.test_cells]).view(-1)
    return grid, wild_type


def in_fold_order(data, grid, wild_type):
    """
    Flatten the prediction grid into the row order of the fold file's test split.
 
    CVData.test_row_order returns cell and gene indices in the exact order the
    rows appear in fold_x_data.txt for the test split. This function uses
    those indices to extract the corresponding predictions from the grid and
    arranges them into a flat array that matches the fold-file row order.
 
    The wild-type-corrected (delta) predictions are computed by subtracting the
    unperturbed prediction of each cell line from every row. no_gene rows
    (wild-type genotype) receive zero delta by construction.
 
    Parameters
    ----------
        data: CVData
            Data container for the current fold.
        grid: torch.Tensor
            Raw knockout predictions of shape (n_genes, n_test_cells), on any device.
        wild_type: torch.Tensor
            Unperturbed predictions of shape (n_test_cells,), on any device.
 
    Returns
    -------
        out: numpy.ndarray
            Raw predictions in fold-file row order, dtype float64.
        delta: numpy.ndarray
            Wild-type-corrected predictions in the same order, dtype float64.
    """

    cells, genes, is_wt = data.test_row_order()
    
    # Map global cell indices to column positions within the test grid
    position = {int(c): j for j, c in enumerate(data.test_cells.tolist())}
    column = np.array([position[int(c)] for c in cells])

    grid = grid.cpu().numpy()
    wild_type = wild_type.cpu().numpy()
    
    # Fill knockout rows from the grid; wild-type rows from the unperturbed predictions
    out = np.empty(len(cells), dtype=np.float64)
    out[~is_wt] = grid[genes[~is_wt], column[~is_wt]]
    out[is_wt] = wild_type[column[is_wt]]

    # Subtract the wild-type prediction of each row's cell line (zero for no_gene rows)
    delta = out - wild_type[column]
    return out, delta


def predict(args):
    """
    Load a checkpoint and write test-set prediction files for one fold.
 
    The checkpoint is located at --checkpoint if provided, otherwise the
    default path {output}/gMCS_Net_fold{fold}_seed{seed}.pt is used. The
    model is reconstructed entirely from the configuration stored in the
    checkpoint, so no architecture arguments need to be passed at prediction time.
 
    Two files are written: raw predictions and wild-type-corrected predictions.
    Both follow the row order of fold_x_data.txt for the test split.
    Quantitative analyses (correlations, rankings) should use the delta file.
 
    Parameters
    ----------
        args: argparse.Namespace
            Parsed command-line arguments.
 
    Returns
    -------
        int
            Exit code, always 0 on success.
    """

    checkpoint_path = args.checkpoint or os.path.join(
        args.output, 'gMCS_Net_fold%d_seed%d.pt' % (args.fold, args.seed))
    
    if not os.path.exists(checkpoint_path):
        sys.exit('missing checkpoint: %s' % checkpoint_path)

    data = CVData(args.data, args.fold, args.device)
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    config = checkpoint['config']
    print('[predict] knockout shift = %g' % config.get('shift', 5.0))
    
    # Reconstruct the model entirely from the saved config
    model = gMCS_Net(data.connections, data.genes_ind, data.gMCS_index, data.threshold,
                     config['w_genes'], config['w_gmcs'], config['T'],
                     criterion=config['criterion'],
                     device=None, # device is set explicitly after .to() below
                     mlp_hidden=config['mlp_hidden'],
                     mlp_dropout=config['mlp_dropout'],
                     lam=config['lam'],
                     delta_training=config['delta'], 
                     shift=config.get('shift', 5.0)).to(args.device)
    model.device = args.device
    model.load_state_dict(checkpoint['state_dict'])

    # ---- predict the test split and write the output files ----
    grid, wild_type = raw_predictions(model, data, args.chunk)
    flat, flat_delta = in_fold_order(data, grid, wild_type)

    os.makedirs(args.output, exist_ok=True)
    raw_file = os.path.join(args.output, 'test_predictions_fold%d_seed%d.txt'
                            % (args.fold, args.seed))
    delta_file = os.path.join(args.output, 'test_predictions_delta_fold%d_seed%d.txt'
                              % (args.fold, args.seed))
    np.savetxt(raw_file, flat, '%.5e')
    np.savetxt(delta_file, flat_delta, '%.5e')

    print('fold %d, seed %d | %d test rows written'
          % (args.fold, args.seed, len(flat)), flush=True)
    print('raw: %s' % os.path.basename(raw_file), flush=True)
    print('delta: %s' % os.path.basename(delta_file), flush=True)
    return 0


def main():
    """Parse the command-line arguments, select the device and run predict()."""

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=os.environ.get('GMCS_DATA', os.path.join(REPO, 'data')),
                        help='directory containing the input data files (Expression.txt, CRISPR.txt, gMCSs.txt, fold files)')
    parser.add_argument('--output', default=os.path.join(REPO, 'results', 'cross-validation'),
                        help='directory where prediction files are written and where the checkpoint is searched for when --checkpoint is not given; created if it does not exist')
    parser.add_argument('--checkpoint', default=None,
                        help='explicit path to the checkpoint file; overrides the default path built from --output, --fold and --seed')
    
    # ---- fold and seed ----
    parser.add_argument('--fold', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 5)),
                        help='cross-validation fold whose test split is predicted (1-5); '
                             'reads SLURM_ARRAY_TASK_ID when set, otherwise defaults to 5')
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed identifying the checkpoint to load; must match the seed used in train.py')
    
    # ---- inference ----
    parser.add_argument('--chunk', type=int, default=32,
                        help='number of genes evaluated per block when building the prediction grid; reduce if GPU memory is limited')
    
    args = parser.parse_args()
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sys.exit(predict(args))


if __name__ == '__main__':
    main()
