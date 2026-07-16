
# =========================
# Imports
# =========================

import sys
import os
import pandas as pd
import numpy as np
import torch
#import torch.utils.data as du
from torch.utils.data import DataLoader, TensorDataset
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import util
from util import *
from neural_network_SLKB import gMCS_Net_SLKB
import argparse
import time
import random
import wandb


# =========================
# 0) Reproducibility
# =========================
# Make training as deterministic as possible across runs and hardware.
seed=123
torch.manual_seed(seed) # Seed for CPU tensors
torch.cuda.manual_seed_all(seed) # Seed for all available CUDA devices
torch.backends.cudnn.deterministic = True #  Is done to ensure that the computations are deterministic, meaning they will produce the same results given the same input.
torch.backends.cudnn.benchmark = False
random.seed(seed)
np.random.seed(seed)


# =========================
# 1) Paths and data
# =========================

parent_dir = 'D:/Laura/gMCS-Net'
path_data = f'{parent_dir}/data'
model_dir = f'{parent_dir}/results/SLKB'

print(path_data)
print(model_dir)


samples_info = pd.read_csv(path_data+f'/SLKB.txt', sep='\t')
genes_index = pd.read_csv(path_data+f'/genes_index.txt', sep='\t', header = None)
cells_index = pd.read_csv(path_data+f'/cell_index.txt', sep='\t', header = None)
expression = pd.read_csv(path_data+f'/Expression.txt', sep='\s+', header = None)
gMCSs = pd.read_csv(path_data+f'/gMCSs.txt', sep='\t')

# Name axes for readability: rows=cells, columns=genes
expression.index = cells_index[0].values
expression.columns = genes_index.iloc[:,0].values


# =========================
# 2) Normalize expression
# =========================
# Use your project-specific normalization from util.normalize_expression.
# Threshold per gene is set to its minimum normalized value (used later by the model).
expression_norm = normalize_expression(expression)
threshold = expression_norm.min(axis=0)


# =========================
# 3) Data combination / expansion
# =========================
# Result is concatenated with transposed normalized expression.
expression_exp = expand_and_KO(expression_norm)
expression_exp = np.concatenate((expression_exp, expression_norm.T), axis = 1)


# =========================
# 4) Training data
# =========================
train_samples = (samples_info.index[samples_info['group'] == 'Train'])
train_features = expression_exp[:, train_samples].transpose()
train_label = samples_info.loc[train_samples, 'Essentiality']
train_data = torch.Tensor(train_features), torch.FloatTensor(np.array(train_label))


# =========================
# 5) Define sparse layer connections
# =========================
connections = layer_connections(genes_index, gMCSss)

# Create index tables for genes and gMCS based on the connectivity structure.
gMCS_index, genes_ind = generate_index(connections, genes_index)


# =========================
# 6) Weights & Biases sweep configuration
# =========================
# Bayesian sweep over a (currently) fixed set of values; you can convert "value" to "values"
# to truly search multiple choices.

sweep_config = {
    'method': 'bayes', # alternatives: 'grid', 'random'

    'metric': {
      'name': 'val_spear_corr', # Optimize validation Spearman correlation
      'goal': 'maximize'
    },

    'parameters': {
        'epochs': {
            'values':[300]
        },
        
        'batch_size': {
            'value': 500
        },
        
        'learning_rate': {
            'value': 0.15
        },
        
        'optimizer': {
            'value': 'sgd'
        },
        
        'decay_rate': {
            'value': 0
        },
        
        'criterion': {
            'value': 'MSE'               
        },
        
        'momentum': {
            'value': 0.97
        },
        
        'w_genes': {
            'value': 2.31
            
        },
        
        'w_gmcs': {
            'value': 1
        },
        
        'T': {
            'value': 8
        },

    }
}


project = 'gMCS_Net'
sweep_name = 'gMCS_Net_LELO_SLKB'
# Create the sweep in W&B; returns a sweep_id used by the agent below.
sweep_id = wandb.sweep(sweep_config, entity="ljareno", project=project)


# =========================
# 7) Training function (executed by W&B agent)
# =========================

def train():
    
    """
    Single training run:
      - Initialize W&B run and read config
      - Build gMCS_Net with given hyperparameters
      - Create DataLoaders
      - Train using model.fit
    
    """
    
    # Initialize W&B run (thread start method is compatible on most platforms)
    run = wandb.init(settings=wandb.Settings(start_method="thread"), save_code=True, name=sweep_name)

    # Hyperparameters / config are available via wandb.config
    config = wandb.config

    # Optional: add notes to the run in the W&B UI
    wandb.run.notes = ""

    # Unpack the sweep-configured hyperparameters
    opt_name = config.optimizer
    lr = config.learning_rate
    momentum = config.momentum
    criterion = config.criterion
    batch_size = config.batch_size
    decay_rate = config.decay_rate
    epochs = config.epochs
    w_genes = round(config.w_genes, 2)
    w_gmcs = round(config.w_gmcs, 2)
    T = config.T
    
    # Print the current configuration for traceability
    print("Current configuration:")
    print(f"Optimizer: {opt_name}")
    print(f"Learning Rate: {lr}")
    print(f"Momentum: {momentum}")
    print(f"Criterion: {criterion}")
    print(f"Batch Size: {batch_size}")
    print(f"Decay Rate: {decay_rate}")
    print(f"Epochs: {epochs}")
    print(f"Weight genes_sparse: {w_genes}")
    print(f"Weight gmcs_sparse: {w_gmcs}")
    print(f"T: {T}")
    
    
    # -------------------------
    # Build the model
    # -------------------------
    model = gMCS_Net_SLKB(connections, 
                     genes_ind, 
                     gMCS_index, 
                     threshold,
                     w_genes, 
                     w_gmcs,
                     T,
                     criterion=criterion)
    
    # Select device (GPU if available)
    cuda_id = 0
    device = torch.device(
        f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu")
   
    # Optional: multi-GPU with DataParallel
    # if torch.cuda.device_count() > 1:
    # # dim = 0 [30, xxx] -> [10, ...], [10, ...], [10, ...] on 3 GPUs
    #     print("Let's use", torch.cuda.device_count(), "GPUs!")
    #     model = nn.DataParallel(model)

    model.to(device)
    
    
    # -------------------------
    # Create Training DataLoader
    # -------------------------
    train_feature, train_label = train_data
    train_label = train_label.view(-1, 1)
    train_label_gpu = train_label.to(device, non_blocking=True)
    train_loader = DataLoader(TensorDataset(train_feature, train_label), batch_size=batch_size, shuffle=True)
    
    # Track gradients/parameters in W&B (may add overhead; disable if not needed)
    wandb.watch(model)
    
    # -------------------------
    # Optimizer selection
    # -------------------------
    optimizer = select_optimizer(opt_name=opt_name, 
                                 model=model, 
                                 learning_rate=lr, 
                                 momentum=momentum)
    
    # -------------------------
    # Train the model
    # -------------------------
    model.fit(train_loader, model_dir, optimizer, epochs, decay_rate)


# =========================
# 8) Launch the sweep agent
# =========================
# Run `train()` once with the given sweep configuration.

wandb.agent(sweep_id, train, count=1)
wandb.finish()


