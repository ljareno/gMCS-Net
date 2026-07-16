
# =========================
# Imports
# =========================

import torch.nn as nn
import sys
import os
import numpy as np
import pandas as pd
import torch
import torch.utils.data as du
from torch.autograd import Variable
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse # for genes_layer
import torch_sparse
import util
from util import *
from sparseLinearNew import SparseLinearNew
from tqdm import tqdm
import wandb
import time
from sklearn.metrics import matthews_corrcoef
import pickle

class gMCS_Net_SLKB(nn.Module):
    
    """
    gMCS-Net model adapted for SLKB data for predicting gene essentiality/viability from gene expression using sparse, biologically-constrained layers. 
    
    Args: 
        - layer_connections: list-like with two arrays of [to, from] string IDs for connectivity.
        - genes_ind: DataFrame mapping gene names <-> integer indices (two columns).
        - gMCS_index: DataFrame mapping gMCS names <-> integer indices (two columns).
        - threshold: float threshold used for initial bias value for genes activation layer.
        - w_genes: initial weight value for genes activation layer.
        - w_gmcs: initial weight value for gMCSs activation layer.
        - T: temperature for smooth-min aggregation. 
        - criterion: 'MSE' or 'MAE' loss.
        - device: torch.device or None (auto-detects CUDA if available).
    
    """
    
    def __init__(self, layer_connections, genes_ind, gMCS_index, threshold, w_genes, w_gmcs, T, criterion, device=None):
        super(gMCS_Net_SLKB, self).__init__()
        
        # -------------------------
        # Store configuration
        # -------------------------
        self.layer_connections = layer_connections
        self.genes_ind = genes_ind
        self.gMCS_index = gMCS_index
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.criterion = self.select_criterion(criterion)
        self.threshold = torch.tensor(threshold, dtype=torch.float32).to(device)
        self.w_genes = w_genes
        self.w_gmcs = w_gmcs
        self.T = T
        
        print(f"[gMCS_Net_SLKB] The loss function {self.criterion} was selected")
        
        # Dimensions
        self.gene_dim = genes_ind.shape[0]
        self.gmcs_dim = gMCS_index.shape[0]
        
        print("[gMCS_Net_SLKB] Number of term-term hierarchy levels:", len(layer_connections))
        print("[gMCS_Net_SLKB] Initialize and define layer dim ... -> DONE")
        
        # -------------------------
        # Build name -> index dictionaries
        # -------------------------
        #genes_ind/gMCS_index are expected to have columns [name, index]
        genes_dict = pd.Series(genes_ind.iloc[:, 0].values, index=genes_ind.iloc[:, 1].values).to_dict()
        gmcs_dict = pd.Series(gMCS_index.iloc[:, 0].values, index=gMCS_index.iloc[:, 1].values).to_dict()
        
        
        # -------------------------
        # Convert string connections to integer index tensors
        # -------------------------
        # gene -> gene connectivity
        output_values = [genes_dict[term] for term in layer_connections[0][:,0]]
        input_values = [genes_dict[term] for term in layer_connections[0][:,1]]
        connections_layer_genes = torch.tensor((output_values, input_values))
        
        # gene -> gMCS connectivity
        output_values = [gmcs_dict[term] for term in layer_connections[1][:,0]]
        input_values = [genes_dict[term] for term in layer_connections[1][:,1]]
        connections_layer_gmcs = torch.tensor((output_values, input_values))
        
        connections_layer_maxpool = torch.tensor((output_values, output_values))

        print("[gMCS_Net_SLKB] Convert layer connections from text to numeric ... -> DONE")

        # -------------------------
        # Define modules
        # -------------------------
        # Genes activation layer: sparse linear with fixed connectivity + sigmoid
        self.add_module('genes_sparse', SparseLinearNew(self.gene_dim, self.gene_dim, connectivity = connections_layer_genes))
        self.add_module('genes_sigmoid', nn.Sigmoid())
        
        # gMCSs activation layer: sparse linear with fixed connectivity + tanh
        self.add_module('gmcs_sparse', SparseLinearNew(self.gene_dim, self.gmcs_dim, connectivity = connections_layer_gmcs))
        self.add_module('gmcs_tanh', nn.Tanh())
        
        # Final layer 
        self.add_module('linear_layer', nn.Linear(1, 1))
        
        
        # -------------------------
        # Initialize weights and biases
        # -------------------------
        
        # Genes activation layer
        self._modules['genes_sparse'].weights.data = torch.tensor([self.w_genes] * self.gene_dim, dtype=torch.float32)
        self._modules['genes_sparse'].bias.data = torch.tensor(-self.threshold, dtype=torch.float32)
        self._modules['genes_sparse'].bias.data *= self._modules['genes_sparse'].weights.data
        
        # gMCSs activation layer
        self._modules['gmcs_sparse'].weights.data = torch.tensor([self.w_gmcs] * connections_layer_gmcs.shape[1], dtype=torch.float32)
        self._modules['gmcs_sparse'].bias.data = torch.tensor([0] * self.gmcs_dim, dtype=torch.float32)
        
        # Final layer
        self._modules['linear_layer'].weight.data = torch.tensor([[1]], dtype=torch.float32)  # Forma: [1, 1]
        self._modules['linear_layer'].bias.data = torch.tensor([-1.5], dtype=torch.float32)
        
        # Freeze selected layers 
        freeze_layers = [self.gmcs_sparse]
        #freeze_layers = [self.sparse_maxpool_1, self.linear_maxpool_2]
        
        for fl in freeze_layers:
            for param in fl.parameters():
                param.requires_grad = False
        
   
    def select_criterion(self, criterion):
        
        """
        Return the selected loss function.
        
        """
        
        if criterion == 'MSE':
            return nn.MSELoss()
        elif criterion == 'MAE':
            return nn.L1Loss()
        else:
            raise ValueError("Invalid criterion. Please choose between 'MSE' and 'MAE'.")
    
    def forward(self, x):

        genes_activity  = self._modules['genes_sigmoid'](self._modules['genes_sparse'](x))
        self.genes_activity = genes_activity # Optional analysis
        genes_activity = genes_activity ** 2
        
        gmcs_activity = self._modules['gmcs_sparse'](genes_activity)
        gmcs_activity = torch.sqrt(gmcs_activity)
        gmcs_activity  = self._modules['gmcs_tanh'](gmcs_activity)
        
        min_activity = -torch.logsumexp(-self.T * gmcs_activity, dim=-1, keepdim = True) / self.T

        linear_output = self._modules['linear_layer'](min_activity)
        
        return linear_output.view(-1)
    
    def masked_loss(self, out, targets):
        
        """
        Compute loss ignoring NaN targets (e.g., missing labels).
        
        """
        
        mask = ~torch.isnan(targets)
        mask = mask.squeeze(1)
        out = out[mask]
        targets = targets[mask]
        loss = self.criterion(out, targets.squeeze())
        return loss
    
    def training_step(self, batch, optimizer):
        
        """
        One optimization step on a batch:
            - forward
            - masked loss 
            - backward + optimizer step 
        """
        
        inputs, targets = batch
        inputs, targets = inputs.to(self.device), targets.to(self.device)
        out = self(inputs)
        loss = self.masked_loss(out, targets) 
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        return {'loss': loss.detach()}
    
    def training_epoch_end(self, outputs):
        
        """
        Aggregate training losses across batche and return epoch-level summary. 
        
        """
        
        batch_losses = [x['loss'] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()
        return {'loss': epoch_loss.item()}
    
    def do_training(self, train_loader, optimizer):
        
        """
        Run full training loop over one epoch and return aggregated metrics dict.
        
        """
        
        outputs = [self.training_step(batch, optimizer) for batch in train_loader]
        return self.training_epoch_end(outputs)
    
    def predict(self, data_loader):
        
        """
        Predict over a DataLoader, returning (y_true, y_pred) tensors on self.device. 
        
        """
        
        y_true = []
        y_pred = []
        self.eval()  
        with torch.no_grad():
            for batch in data_loader:
                inputs, targets = batch
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                out = self(inputs)  # Generate predictions
                y_true.append(targets.cpu().numpy())
                y_pred.append(out.detach().cpu().numpy())
        y_true = np.concatenate(y_true).flatten()
        y_pred = np.concatenate(y_pred).flatten()
        return torch.tensor(y_true).to(self.device), torch.tensor(y_pred).to(self.device)
    
    def fit(self, train_loader, model_dir, optimizer, epochs, decay_rate, save_model=True):
        
        """
        Train for multiple epochs, validate each epoch, log metrics to Weights & Biases, optionally save the best model (by lowest val loss and best Spearman), and generate plots.
        
        """
        
        best_train_loss = float('inf')
        best_train_spearman = -float('inf')
        self.train() 
        history_train = []

        optimizer.zero_grad()
        lr0 = optimizer.param_groups[0]['lr'] # extract learning rate

        for epoch in tqdm(range(epochs), desc="Training gMCS_Net", unit="epoch"):
            
            # ----- Training -----
            train_epoch_end = self.do_training(train_loader, optimizer)
            history_train.append(train_epoch_end)
            
            # ----- Predictions for metrics/plots -----
            train_labels, train_predicts = self.predict(train_loader)
            
            # Save genes_activity as .csv if needed
            # if hasattr(self, "genes_activity"):
            #     save_path = f"D:/Laura/gMCS-EssNet/results/genes_activity_freeze_all_norm_{epoch}.csv"
            #     df = pd.DataFrame(self.genes_activity.detach().cpu().numpy())  # Convertir a DataFrame
            #     df.to_csv(save_path, index=False)

            # ----- Correlations -----
            train_corr_pear = pearson_corr(train_predicts, train_labels) # compute correlation
            train_corr_spearman = spearman_corr(train_predicts.cpu().detach().numpy(), train_labels.cpu())
            
            # ----- Binary MCC at fixed threshold -----
            mcc_th = -0.6
            train_predicts_binary = (train_predicts < mcc_th).to(torch.int).cpu().numpy()
            train_labels_binary = (train_labels < mcc_th).to(torch.int).cpu().numpy()
            train_mcc = matthews_corrcoef(train_labels_binary, train_predicts_binary)
    
            # ----- Log metrics to Weights & Biases -----
            wandb.log({"epoch": epoch,
                        "train_loss": train_epoch_end['loss'],
                        "train_pear_corr": train_corr_pear,
                        "train_spear_corr":  train_corr_spearman,
                        "train_mcc": train_mcc})

            # Console progress snapshot every 10 epochs
            if epoch % 10 == 0:  # Show tqdm progress every 10 epochs
                tqdm.write(f'[gMCS_Net_SLKB][fit] Epoch {epoch}/{epochs} - mean_train_loss: {train_epoch_end}/n')
        
            # ----- Save best model (by lowest val loss and best val spearman) -----
            if save_model:
                # Save best model
                if (train_epoch_end['loss'] < best_train_loss and train_corr_spearman >= best_train_spearman):
                    best_train_loss = train_epoch_end['loss']
                    best_train_spearman = train_corr_spearman
                    torch.save(self, model_dir + '/gMCS_Net_LELO_SLKB_model.pt')
            
            # ----- Learning rate decay -----
            optimizer.param_groups[0]['lr'] = lr0*(1/(1+decay_rate*epoch)) # or epoch*epoch
            torch.cuda.empty_cache()
        
        # ----- Final diagnostic plot using last-epoch preds/labels -----
        plot_real_vs_pred(
                        title='Training',
                        pred=train_predicts,
                        labels=train_labels,
                        spear_cor=train_corr_spearman,
                        pear_cor=train_corr_pear,
                        mcc = train_mcc,
                        path=model_dir+'/pred_vs_real_train_gMCS_Net_LELO_SLKB.png'
                        )
        