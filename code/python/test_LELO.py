
# =========================
# Imports
# =========================

import sys
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
import util
from util import *
import argparse
from sklearn.metrics import matthews_corrcoef


# =========================
# Test / evaluation function
# =========================

def test(model_file, test_data, output_dir, criterion, batch_size, device):
    
    """
    Evaluate a saved model on test data and export metrics/predictions.

    Args:
        - model_file (str): Path to a torch-saved model.
        - test_data (Tuple[Tensor, Tensor]): (features, labels) tensors.
        - output_dir (str): Directory to save outputs (plots/arrays/text).
        - criterion: PyTorch loss, e.g., nn.MSELoss().
        - batch_size (int): Batch size for DataLoader.
        - device (torch.device): CPU or CUDA device.

    """
    
    # Load serialized model and move to device
    model = torch.load(model_file)
    model.to(device) 

    model.eval()
    
    # AdaptiveMaxPool1d with return_indices to extract argmin-like info later
    maxpool_layer = nn.AdaptiveMaxPool1d(1, return_indices=True)
    
    # Build DataLoader from provided tensors
    test_feature, test_label = test_data
    test_label = test_label.view(-1, 1)
    test_label_gpu = test_label.to(device, non_blocking=True)
    test_loader = DataLoader(TensorDataset(test_feature, test_label), batch_size=batch_size, shuffle=False)
    
    # Collect predictions and pool indices across batches
    test_predict = torch.zeros(0, 1, device=device)
    all_indices = []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs, targets = batch
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass through the model
            out = model(inputs)
            out = out.view(-1, 1)
            test_predict = torch.cat([test_predict, out])
            
            # ---- Reconstruct internal activations to extract "min" indices ----
            # 1) Gene activity (+ sigmoid), then square 
            genes_activity = model._modules['genes_sigmoid'](model._modules['genes_sparse'](inputs))
            genes_activity = genes_activity ** 2
            
            # 2) gMCS activity with sqrt + tanh shaping
            gmcs_activity = model._modules['gmcs_sparse'](genes_activity)
            gmcs_activity = torch.sqrt(gmcs_activity)
            gmcs_activity = model._modules['gmcs_tanh'](gmcs_activity)
    
            # 3) Convert smooth-min to a max problem by sign inversion and pool
            inverted = -gmcs_activity.unsqueeze(1)  # shape: (B, 1, F)
            _, indices = maxpool_layer(inverted)
    
            batch_indices = indices.cpu().numpy()
            all_indices.append(batch_indices)
            
    # Concatenate pooled indices for all batches and flatten properly
    all_indices = np.concatenate(all_indices, axis=0)
    all_indices_2d = all_indices.reshape(all_indices.shape[0], -1)
    
    # ---------- Metrics ----------
    test_cum_loss=criterion(test_predict, test_label_gpu)
    test_corr = pearson_corr(test_predict, test_label_gpu)
    test_corr_spearman = spearman_corr(test_predict.cpu().detach().numpy(), test_label_gpu.cpu())
    
    # Binary MCC using a fixed threshold in the original scale
    umbral = -0.6
    test_predicts_binary = (test_predict < umbral).to(torch.int).cpu().numpy()
    test_labels_binary = (test_label < umbral).to(torch.int).cpu().numpy()
    test_mcc = matthews_corrcoef(test_labels_binary, test_predicts_binary)
    
    # Console report
    print('Test loss: {:.4f}'.format(test_cum_loss))
    print('Test Corr (p): {:.4f}'.format(test_corr))
    print('Test Corr (s): {:.4f}'.format(test_corr_spearman))
    print('Test MCC: {:.4f}'.format(test_mcc))
    
    # ---------- Plots & Exports ----------
    plot_real_vs_pred(
                    title='Test',
                    pred=test_predict,
                    labels=test_label,
                    spear_cor=test_corr_spearman,
                    pear_cor=test_corr,
                    mcc = test_mcc,
                    path=model_dir+'/pred_vs_real_test_LELO_fold3_sd5.png'
                    )
    
    # Save pooled indices (argmin proxies), predictions, and a text summary
    np.savetxt(output_dir + '/test_indices_LELO_fold3_sd5.txt', all_indices_2d, fmt='%d')
    np.savetxt(output_dir+'/test_predictions_LELO_fold3_sd5.txt', test_predict.cpu().detach().numpy(),'%.5e')


# =========================
# Paths and data
# =========================
parent_dir = 'D:/Laura/gMCS-Net'
path_data = f'{parent_dir}/data'
model_dir = f'{parent_dir}/results/LELO/sd5'
best_model = f'{model_dir}/gMCS_Net_LELO_fold3_sd5_model.pt'

samples_info = pd.read_csv(path_data+f'/fold_3_data_LELO.txt', sep='\t')
genes_index = pd.read_csv(path_data+f'/genes_index.txt', sep='\t', header = None)
cells_index = pd.read_csv(path_data+f'/cell_index.txt', sep='\t', header = None)
expression = pd.read_csv(path_data+f'/Expression.txt', sep='\s+', header = None)

# Name axes for readability
expression.index = cells_index[0].values
expression.columns = genes_index.iloc[:,0].values


# =========================
# Normalization
# =========================
expression_norm = normalize_expression(expression)
threshold = expression_norm.min(axis=0)


# =========================
# Data combination / expansion
# =========================
expression_exp = expand_and_KO(expression_norm)
expression_exp = np.concatenate((expression_exp, expression_norm.T), axis = 1)


# =========================
# Split into train/val/test
# =========================
train_data, validation_data, test_data = prepare_data(samples_info, expression_exp)


# =========================
# Test
# =========================
criterion=nn.MSELoss()
batch_size = 500
cuda_id = 0
device = torch.device(
    f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu")
test(best_model, test_data, model_dir, criterion, batch_size, device)


