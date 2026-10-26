# =========================
# Training entry point for gMCS-Net on all metabolic tasks
# =========================

"""
Trains gMCS-Net on one leave-cell-lines-out fold using the gMCSs of the 57
Human-GEM metabolic tasks (data/tasks, built by code/R/prepare_tasks_data.R)
instead of the gMCSs of biomass production only.

The training procedure is the same as in train.py. The differences are:
    1. --data defaults to data/tasks and --output to results/tasks/cross-validation.
    2. --wandb-project defaults to gMCS-Net-tasks.
    3. grid_configurations() is a reduced 15-configuration grid (5 MLP widths x
       3 weight decays, lr 3e-3, dropout 0) centred on the configuration selected for
       the biomass model, because each epoch is ~4x slower than in the biomass model
       (564 genes, 15,547 gMCSs).
Model, loss, optimiser, early stopping and output files are the same as in train.py,
so predict.py can be used directly on the resulting checkpoints
(python predict.py --data ../../data/tasks --output ../../results/tasks/cross-validation --fold k).

FILES WRITTEN
-------------
Checkpoints and the metrics CSV are written to --output. The naming pattern
for checkpoints is gMCS_Net_fold{fold}_seed{seed}.pt. To change it, edit the
name variable inside the if not args.grid block in main(). The metrics
CSV is named metrics_fold{fold}.csv; edit csvfile in main() to rename it.
 
ARCHITECTURE AND OBJECTIVE
---------------------------
The model uses structured minibatches: each step draws a random block of genes and a
random block of cell lines, and evaluates the full (genes x cell lines) prediction grid.
This layout is required by the within-gene loss term, which estimates the per-gene mean
across cell lines inside the batch — a mean that would be noise if estimated from the one
or two samples per gene that a flat random batch would provide.
 
OPTIMISER
---------
Adam with weight decay applied only to the MLP branch. The gene activation layer and
the linear read-out are left unregularised, so that adding the MLP does not implicitly
shrink the other parameters towards zero. Two parameter groups are created inside
make_optimizer for this purpose.
 
EARLY STOPPING
--------------
Training monitors the validation loss (the same reweighted objective used for training)
and stops when it has not improved by more than 1e-9 for --patience consecutive
epochs. The best state dict is restored before the checkpoint is saved.
 
LEARNING-RATE SCHEDULE
-----------------------
--schedule constant (default) keeps the rate fixed throughout.
--schedule cosine   anneals from the initial rate to zero over the full epoch budget.
Note: cosine annealing interacts with early stopping — as the rate approaches zero the
model essentially stops moving, so the patience counter rarely fires and the epoch budget
effectively becomes a hyperparameter to be selected on validation loss.
 
GRID SEARCH
-----------
The defaults are the configuration selected for the biomass model (see train.py):
 
    learning rate 3e-3, mlp_hidden 8, weight decay 1e-3, dropout 0.
 
Pass --grid to run the reduced 15-configuration search around it on a given fold. Grid runs do not save
individual checkpoints; only the metrics CSV is written. To change the grid values,
edit grid_configurations().
 
RESUMING
--------
If a metrics CSV already exists, any (configuration, seed) combination already
recorded in it is skipped automatically.
 
EXAMPLES
--------
    # default configuration, fold 1, seed 0
    python train_tasks.py --fold 1 --seed 0
 
    # train multiple seeds with the default configuration
    python train_tasks.py --fold 1 --seeds 0 1 2
 
    # reduced hyperparameter grid search on fold 1 (all-tasks model)
    python train_tasks.py --fold 1 --seed 0 --grid --output ../../results/tasks/grid
"""


import argparse
import itertools
import os
import time
import numpy as np
import pandas as pd
import torch
from data_cv import CVData
from neural_network import gMCS_Net

# W&B is optional: the script runs without it (metrics still go to stdout and CSV).
try:
    import wandb
except ImportError:
    wandb = None

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def build_model(data, config, device):
    """
    Instantiate gMCS_Net from a fold's data and a configuration dict.
 
    The model is built on the CPU first (device=None) and then moved to
    device. This avoids a mismatch where the threshold bias is placed on the
    GPU while the sparse weight buffers are still on the CPU, which would cause
    the in-place bias scaling to fail.
 
    Parameters
    ----------
        data: CVData
            Data container for the current fold. Provides connectivity structures,
            gene/gMCS index tables, and the expression threshold for bias initialisation.
        config: dict
            Full training configuration. Must contain:
            w_genes, w_gmcs, T, criterion,
            mlp_hidden, mlp_dropout, lam, delta, shift.
        device: torch.device
            Target device (CPU or CUDA).
 
    Returns
    -------
        gMCS_Net
            Initialised model on device.
    """

    model = gMCS_Net(data.connections, data.genes_ind, data.gMCS_index, data.threshold,
                     config['w_genes'], config['w_gmcs'], config['T'],
                     criterion=config['criterion'],
                     device=None,
                     mlp_hidden=config['mlp_hidden'],
                     mlp_dropout=config['mlp_dropout'],
                     lam=config['lam'],
                     delta_training=config['delta'],
                     shift=config['shift'])
    model = model.to(device)
    model.device = device
    return model


def make_optimizer(model, config):
    """
    Build an Adam optimiser with weight decay applied only to the MLP branch.
 
    Trainable parameters are split into two groups:
 
    * MLP parameters (names starting with mlp_): receive weight_decay.
    * All other trainable parameters (gene activation layer, linear read-out):
      receive weight_decay=0 so that the diagonal map is not shrunk towards
      zero when the MLP branch is active.
 
    Parameters
    ----------
        model: gMCS_Net
        config: dict
            Must contain lr (learning rate) and weight_decay.
 
    Returns
    -------
        torch.optim.Adam
    """

    mlp_params, base_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (mlp_params if name.startswith('mlp_') else base_params).append(param)
 
    groups = [{'params': base_params, 'weight_decay': 0.0}]
    if mlp_params:
        groups.append({'params': mlp_params, 'weight_decay': config['weight_decay']})
    return torch.optim.Adam(groups, lr=config['lr'])


def make_scheduler(optimizer, config, epochs):
    """
    Return a learning-rate scheduler, or None when a constant rate is used.
 
    Parameters
    ----------
        optimizer: torch.optim.Optimizer
        config: dict
            Must contain key schedule ('constant' or 'cosine').
        epochs: int
            Total epoch budget (used as T_max for cosine annealing).
 
    Returns
    -------
        torch.optim.lr_scheduler or None
    """

    if config.get('schedule', 'constant') == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    return None


def validation_loss(model, data, all_genes, chunk):
    """
    Evaluate the reweighted training objective on the full validation split.
    
    The prediction grid is built in gene-wise blocks of chunk genes to
    bound peak memory. The loss is computed with model.reweighted_loss,
    the same objective used during training, so this value is directly
    comparable to the training loss and suitable for early stopping.
 
    Parameters
    ----------
        model: gMCS_Net
        data: CVData
            Provides: validation_cells, expression, and targets.
        all_genes: torch.LongTensor
            Indices of all genes in column order (from data.all_genes())
        chunk: int
            Number of genes evaluated per block. Reduce if GPU memory is limited.
 
    Returns
    -------
        float
            Reweighted loss on the validation split.
    """

    model.eval()
    with torch.no_grad():
        blocks = [model.predict_grid(data.expression, data.validation_cells,
                                     all_genes[i:i + chunk])
                  for i in range(0, len(all_genes), chunk)]
        pred = torch.cat(blocks, dim=0)
        target = data.targets(data.validation_cells, all_genes)
        return float(model.reweighted_loss(pred, target))


def train_one(data, config, seed, args, all_genes):
    """
    Train a single (configuration, seed) combination and return the results.
 
    Each epoch runs args.steps_per_epoch minibatch steps. Each step samples
    args.genes_per_batch genes and args.cells_per_batch cell lines at
    random, evaluates the full (genes x cell lines) prediction grid via
    model.predict_grid, computes model.reweighted_loss, and updates the
    parameters via Adam. After each epoch the validation loss is evaluated on
    the full validation split. Early stopping restores the best state dict when
    no improvement is seen for ``args.patience`` consecutive epochs.
 
    If Weights & Biases is available and --wandb-project is non-empty, a run
    is initialised for each (config, seed) pair. Per-epoch metrics (training loss,
    validation loss, learning rate) are logged. The run name follows the pattern
    fold{fold}_seed{seed}; edit the name argument to wandb.init to
    change it.
 
    Parameters
    ----------
        data: CVData
            Data container for the current fold.
        config: dict
            Full hyperparameter configuration for this run.
        seed: int
            Random seed for PyTorch and NumPy.
        args: argparse.Namespace
            Parsed command-line arguments (provides training loop settings).
        all_genes: torch.LongTensor
            Indices of all genes, from data.all_genes().
 
    Returns
    -------
        metrics: dict
            Training summary: fold, seed, epochs trained, best validation loss,
            and all config keys.
        best_state: dict
            Model state dict at the epoch with the lowest validation loss.
    """

    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- optional W&B run (one per (config, seed)) ----
    run = None
    if wandb is not None:
        run = wandb.init(
            project=getattr(args, 'wandb_project', 'gMCS-Net'),
            name='fold%d_seed%d' % (data.fold, seed),
            config={'fold': data.fold,
                    'seed': seed,
                    'w_genes': config['w_genes'],
                    'w_gmcs': config['w_gmcs'],
                    'T': config['T'],
                    'criterion': config['criterion'],
                    'mlp_hidden': config['mlp_hidden'],
                    'mlp_dropout': config['mlp_dropout'],
                    'lr': config['lr'],
                    'weight_decay': config['weight_decay'],
                    'lam': config['lam'],
                    'delta': config['delta'],
                    'schedule': config.get('schedule', 'constant'),
                    'epochs_max': args.epochs,
                    'patience': args.patience,
                    'steps_per_epoch': args.steps_per_epoch,
                    'genes_per_batch': args.genes_per_batch,
                    'cells_per_batch': args.cells_per_batch,
                    'shift': config['shift']},
                    reinit=True,)

    model = build_model(data, config, args.device)
    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config, args.epochs)

    n_train = len(data.train_cells)
    best_loss, best_state, bad_epochs, epoch = float('inf'), None, 0, 0

    for epoch in range(args.epochs):
        model.train()

        # ---- structured minibatch loop ----
        step_losses = []
        for _ in range(args.steps_per_epoch):
            genes = all_genes[torch.randperm(data.n_genes, device=args.device)[:args.genes_per_batch]]
            cells = data.train_cells[torch.randperm(n_train, device=args.device)[:args.cells_per_batch]]

            pred = model.predict_grid(data.expression, cells, genes)
            target = data.targets(cells, genes)
            loss = model.reweighted_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step_losses.append(loss.item())

        if scheduler is not None:
            scheduler.step()

        current = validation_loss(model, data, all_genes, args.chunk)

        # ---- W&B per-epoch log ----
        if run is not None:
            wandb.log({'epoch': epoch,
                       'train_loss': float(np.mean(step_losses)),
                       'val_loss': current,
                       'lr': optimizer.param_groups[0]['lr'],}, step=epoch)
            
        # ---- early stopping ----
        if current < best_loss - 1e-9:
            best_loss, bad_epochs = current, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    model.load_state_dict(best_state)
    metrics = dict(fold=data.fold, seed=seed, epochs=epoch + 1,
                   validation_loss=best_loss, **config)

    if run is not None:
        wandb.summary.update({'best_val_loss': best_loss, 'epochs_trained': epoch + 1})
        run.finish()
        
    return metrics, best_state


def grid_configurations():
    """
    Return the hyperparameter configurations for the reduced grid search used
    for the all-metabolic-tasks model.

    Running the 96-configuration grid of train.py would take ~6-7 days for this
    model, so the grid is reduced and centred on the configuration selected for biomass
    (lr 3e-3, mlp_hidden 8, weight decay 1e-3, dropout 0):
        1 learning rate x 5 MLP widths x 3 weight decays x 1 dropout = 15 configurations.

    Selection is done by validation loss. To change the grid values, edit the
    itertools.product call below.

    Returns
    -------
        list of dict
            Each dict has keys lr, mlp_hidden, weight_decay, mlp_dropout.
    """

    grid = []
    for lr, hidden, wd, dropout in itertools.product(
            [3e-3], # learning rates
            [4, 8, 16, 32, 64], # MLP hidden units
            [0.0, 1e-4, 1e-3], # weight decay values
            [0.0]): # dropout probabilities
        grid.append(dict(lr=lr, mlp_hidden=hidden, weight_decay=wd, mlp_dropout=dropout))
    return grid


def main():
    """
    Parse the command-line arguments, load the fold data and train every
    (configuration, seed) combination requested.

    With --grid, all configurations from the reduced grid_configurations() are trained with
    a single seed and only the metrics CSV is written; the best configuration by
    validation loss is printed at the end. Otherwise the configuration given on the
    command line is trained for each seed and a checkpoint is saved per seed.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=os.environ.get('GMCS_DATA', os.path.join(REPO, 'data', 'tasks')),
                        help='directory containing Expression.txt, CRISPR.txt, gMCSs.txt and the fold files')
    parser.add_argument('--output', default=os.path.join(REPO, 'results', 'tasks', 'cross-validation'),
                        help='directory where checkpoints and the metrics CSV are written; created if it does not exist')
    parser.add_argument('--fold', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 1)),
                        help='cross-validation fold to train (1-5); reads SLURM_ARRAY_TASK_ID when set, otherwise defaults to 1')
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed for parameter initialisation and minibatch sampling')
    parser.add_argument('--seeds', type=int, nargs='*', default=None,
                        help='train multiple seeds with the same configuration')
 
    # model architecture
    parser.add_argument('--w-genes', type=float, default=2.31,
                        help='initial weight for the gene activation layer')
    parser.add_argument('--w-gmcs', type=float, default=1.0,
                        help='initial weight for the gMCS activation layer')
    parser.add_argument('--T', type=float, default=8.0,
                        help='temperature for the smooth-min (log-sum-exp) aggregation; '
                             'higher values give a sharper approximation to the true minimum')
    parser.add_argument('--criterion', choices=['MSE', 'MAE'], default='MSE',
                        help='base loss function: MSE (mean squared error) or '
                             'MAE (mean absolute error)')
    parser.add_argument('--mlp-hidden', type=int, default=8,
                        help='number of hidden units in the MLP input correction; '
                             '0 disables the MLP and uses the diagonal gene layer only')
    parser.add_argument('--mlp-dropout', type=float, default=0.0,
                        help='dropout probability applied to MLP hidden units (0.0 = no dropout)')
    parser.add_argument('--shift', type=float, default=5.0,
                        help='amount subtracted from the normalised expression of the target gene to simulate its knockout')
 
    # training objective
    parser.add_argument('--lam', type=float, default=5.0,
                        help='weight of the within-gene interaction loss term; '
                             '0 reduces the objective to the plain criterion loss')
    parser.add_argument('--delta', dest='delta', action='store_true', default=True,
                        help='train on wild-type-corrected (delta) predictions (default)')
    parser.add_argument('--no-delta', dest='delta', action='store_false',
                        help='train on raw (uncorrected) predictions instead of delta')
 
    # optimisation
    parser.add_argument('--lr', type=float, default=3e-3,
                        help='initial learning rate for Adam')
    parser.add_argument('--weight-decay', type=float, default=1e-3,
                        help='L2 weight decay applied to the MLP branch only')
    parser.add_argument('--epochs', type=int, default=800,
                        help='maximum number of training epochs '
                             '(early stopping may terminate before this)')
    parser.add_argument('--patience', type=int, default=50,
                        help='number of epochs without validation improvement '
                             'before early stopping is triggered')
    parser.add_argument('--steps-per-epoch', type=int, default=40,
                        help='number of minibatch steps per epoch')
    parser.add_argument('--genes-per-batch', type=int, default=64,
                        help='number of genes sampled per minibatch step')
    parser.add_argument('--cells-per-batch', type=int, default=160,
                        help='number of cell lines sampled per minibatch step')
    parser.add_argument('--schedule', choices=['constant', 'cosine'], default='constant',
                        help='learning-rate schedule: constant (default) or '
                             'cosine annealing from --lr to 0 over --epochs epochs')
    parser.add_argument('--chunk', type=int, default=32,
                        help='number of genes evaluated per block when computing '
                             'the validation loss; reduce if GPU memory is limited')
    
    # ---- grid search ----
    parser.add_argument('--grid', action='store_true',
                        help='run the full a-priori hyperparameter grid (see '
                             'grid_configurations()) instead of the default single '
                             'configuration; grid runs do not save checkpoints')
    
    # ---- logging ----
    parser.add_argument('--wandb-project', default='gMCS-Net-tasks',
                        help='Weights & Biases project name; pass "" to disable W&B logging')
    args = parser.parse_args()
 
    # Allow disabling W&B at runtime without uninstalling the package
    if args.wandb_project == '':
        global wandb
        wandb = None

    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output, exist_ok=True)
    
    # Output file names — edit here to rename
    csvfile = os.path.join(args.output, 'metrics_fold%d.csv' % args.fold)

    data = CVData(args.data, args.fold, args.device)
    all_genes = data.all_genes()

    # Resume: skip any (configuration, seed) already recorded in the CSV
    rows, done = [], set()
    if os.path.exists(csvfile):
        previous = pd.read_csv(csvfile)
        rows = previous.to_dict('records')
        done = {(float(r['lr']), int(r['mlp_hidden']), float(r['weight_decay']),
                 float(r['mlp_dropout']), int(r['seed']),
                 str(r.get('schedule', 'constant')), float(r.get('shift', 5.0))) for r in rows}

    # ---- build the list of configurations to train ----
    # Hyperparameters fixed across all configurations in this run
    base = dict(w_genes=args.w_genes, w_gmcs=args.w_gmcs, T=args.T,
                criterion=args.criterion, lam=args.lam, delta=args.delta,
                schedule=args.schedule, shift=args.shift)
    
    if args.grid:
        configurations = [dict(c, **base) for c in grid_configurations()]
        seeds = [args.seed]
    else:
        configurations = [dict(lr=args.lr, mlp_hidden=args.mlp_hidden,
                               weight_decay=args.weight_decay, mlp_dropout=args.mlp_dropout, **base)]
        seeds = args.seeds if args.seeds else [args.seed]

    # ---- training loop ----
    for config in configurations:
        for seed in seeds:
            key = (float(config['lr']), int(config['mlp_hidden']), float(config['weight_decay']),
                   float(config['mlp_dropout']), int(seed),
                   str(config.get('schedule', 'constant')), float(config['shift']))
            if key in done:
                print('skipped (already in CSV): H%d lr%.0e wd%.0e drop%g seed%d'
                      % (config['mlp_hidden'], config['lr'], config['weight_decay'],
                         config['mlp_dropout'], seed), flush=True)
                continue

            started = time.time()
            metrics, state = train_one(data, config, seed, args, all_genes)
            rows.append(metrics)
            # Rewrite the CSV after every run so that an interrupted job can be resumed
            pd.DataFrame(rows).to_csv(csvfile, index=False)

            if not args.grid:
                # Checkpoint file name — edit here to rename
                name = 'gMCS_Net_fold%d_seed%d.pt' % (args.fold, seed)
                torch.save({'state_dict': state, 'config': config,
                            'fold': args.fold, 'seed': seed, 'metrics': metrics},
                           os.path.join(args.output, name))

            print('H%-3d lr%.0e wd%.0e drop%g seed%d | val %.5f | %d epochs | %.0f s'
                  % (config['mlp_hidden'], config['lr'], config['weight_decay'],
                     config['mlp_dropout'], seed, metrics['validation_loss'],
                     metrics['epochs'], time.time() - started), flush=True)

    if args.grid and rows:
        table = pd.DataFrame(rows)
        winner = table.loc[table.validation_loss.idxmin()]
        print('', flush=True)
        print('best configuration by validation loss: '
              'mlp_hidden=%d lr=%.0e weight_decay=%.0e dropout=%g'
              % (winner.mlp_hidden, winner.lr, winner.weight_decay, winner.mlp_dropout),
              flush=True)

    print('done', flush=True)


if __name__ == '__main__':
    main()
