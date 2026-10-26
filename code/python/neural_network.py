# ==========================
# gMCS-Net model definition
# ==========================
 
"""
Neural network model for predicting gene essentiality from gene expression.
 
The model (gMCS_Net) uses biologically-constrained sparse layers derived from
Genetic Minimal Cut Sets (gMCSs) to structure the computation. All hyperparameters
are passed at construction time and stored in the training checkpoint, so the model
can be reconstructed exactly from the saved config without any additional arguments.
 
The constant KNOCKOUT_SHIFT controls how a gene knockout is represented in the
normalised expression space. Set it with --shift in train.py
"""

import torch.nn as nn
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from sparseLinearNew import SparseLinearNew

try:
    import torch_sparse
except ImportError:
    torch_sparse = None

# Default amount subtracted from a gene's normalised expression to simulate its knockout.
# The value actually used is stored in the model (self.shift) and in the checkpoint config.
KNOCKOUT_SHIFT = 5.0


class gMCS_Net(nn.Module):
    """
    Neural network for predicting gene essentiality from gene expression using
    biologically-constrained sparse layers derived from Genetic Minimal Cut Sets (gMCSs).
 
    Architecture
    ------------
    The network maps a normalised gene expression profile to an essentiality score
    through four successive transformations:
 
    1. Gene activation layer (input_layer + sigmoid squared):
       Each gene's expression is mapped to an activity value in [0, 1]. The
       pre-activation is computed by a sparse diagonal map (one weight and one bias
       per gene) optionally augmented by a shared MLP that reads the full expression
       profile and adds a per-gene correction, capturing cross-gene context that the
       diagonal map cannot represent.
 
    2. gMCS activation layer (sparse linear + sqrt + tanh):
       Gene activities are aggregated within each gMCS via a sparse linear map whose
       connectivity is fixed to the gMCS membership table. The sqrt and tanh implement
       a fuzzy-OR over member genes: a gMCS is active when at least one member gene
       is active. The gMCS weights are frozen throughout training.
 
    3. Smooth-min aggregation (log-sum-exp):
       A differentiable approximation to the minimum across all gMCS activities,
       acting as a fuzzy-AND. A cell line is predicted to be robust if it retains
       at least one intact gMCS.
 
    4. Linear read-out:
       A single affine unit maps the smooth-min value to the predicted essentiality
       score. Initialised with weight 1 and bias -1.5.
 
    Parameters
    ----------
        layer_connections: list of numpy.ndarray
            Two-element list [layer1, layer2] as returned by
            data_cv._layer_connections. Each array holds string (to, from) pairs
            encoding the sparse connectivity.
        genes_ind: pandas.DataFrame
            Two-column table mapping integer indices (column 0) to gene IDs (column 1),
            as returned by data_cv._generate_index.
        gMCS_index: pandas.DataFrame
            Two-column table mapping integer indices (column 0) to gMCS labels (column 1).
        threshold: numpy.ndarray
            Per-gene minimum of the normalised expression matrix (shape: n_genes).
            Used to initialise the bias of the gene activation layer so that the
            initial gene activity is near zero for every gene.
        w_genes: float
            Initial uniform weight for all connections in the gene activation layer.
        w_gmcs: float
            Initial uniform weight for all connections in the gMCS aggregation layer.
        T: float
            Temperature for the smooth-min (log-sum-exp) aggregation. Higher values
            give a sharper approximation to the true minimum.
        criterion: str
            Base loss function: 'MSE' (mean squared error) or 'MAE' (mean
            absolute error). Used by both reweighted_loss and stored for reference.
        device: torch.device or None
            Device for the threshold tensor. If None, CUDA is used when available,
            otherwise CPU. The model itself should be moved to the target device with
            .to(device) after construction.
        mlp_hidden: int
            Number of hidden units in the MLP input correction. Set to 0 to use the
            diagonal gene activation layer only (no cross-gene context).
        mlp_dropout: float
            Dropout probability applied to the MLP hidden units during training.
            0.0 disables dropout.
        lam: float
            Weight of the within-gene interaction term in reweighted_loss. 0.0
            reduces the loss to the plain criterion. Positive values penalise errors
            in the cell-line-specific component of essentiality.
        delta_training: bool
            If True, predict_grid subtracts the wild-type prediction from each
            knockout prediction, training the model on the selective effect of the
            knockout rather than on absolute essentiality.
        shift: float
            Amount subtracted from the normalised expression of the knocked-out gene (default 5.0).
    """
    
    def __init__(self, layer_connections, genes_ind, gMCS_index, threshold, w_genes, w_gmcs, T, criterion, 
                 device=None, mlp_hidden=0, mlp_dropout=0.0, lam=0.0, delta_training=False, shift=KNOCKOUT_SHIFT):
        super(gMCS_Net, self).__init__()
        
        # ---- store configuration ----
        self.layer_connections = layer_connections
        self.genes_ind = genes_ind
        self.gMCS_index = gMCS_index
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.criterion = self.select_criterion(criterion)
        self.threshold = torch.tensor(threshold, dtype=torch.float32).to(device)
        self.w_genes = w_genes
        self.w_gmcs = w_gmcs
        self.T = T
        self.shift = float(shift)
        
        # ---- dimensions ----
        self.gene_dim = genes_ind.shape[0]
        self.gmcs_dim = gMCS_index.shape[0]
        
        # ---- name-to-index dictionaries ----
        genes_dict = pd.Series(genes_ind.iloc[:, 0].values, index=genes_ind.iloc[:, 1].values).to_dict()
        gmcs_dict = pd.Series(gMCS_index.iloc[:, 0].values, index=gMCS_index.iloc[:, 1].values).to_dict()
        
        # ---- convert string connections to integer index tensors ----
        # Gene-to-gene connectivity for the gene activation layer
        output_values = [genes_dict[term] for term in layer_connections[0][:,0]]
        input_values = [genes_dict[term] for term in layer_connections[0][:,1]]
        connections_layer_genes = torch.tensor((output_values, input_values))
        
        # Gene-to-gMCS connectivity for the gMCSs activation layer
        output_values = [gmcs_dict[term] for term in layer_connections[1][:,0]]
        input_values = [genes_dict[term] for term in layer_connections[1][:,1]]
        connections_layer_gmcs = torch.tensor((output_values, input_values))
        
        # ---- define modules ----
        # Gene activation layer: sparse diagonal map + sigmoid
        self.add_module('genes_sparse', SparseLinearNew(self.gene_dim, self.gene_dim, connectivity = connections_layer_genes))
        self.add_module('genes_sigmoid', nn.Sigmoid())
        
        # gMCSs activation layer: sparse gene-to-gMCS map + tanh
        self.add_module('gmcs_sparse', SparseLinearNew(self.gene_dim, self.gmcs_dim, connectivity = connections_layer_gmcs))
        self.add_module('gmcs_tanh', nn.Tanh())
        
        # Final layer 
        self.add_module('linear_layer', nn.Linear(1, 1))
        
        
        # ---- initialise weights and biases ----
        # Genes activation layer
        self._modules['genes_sparse'].weights.data = torch.tensor([self.w_genes] * self.gene_dim, dtype=torch.float32)
        self._modules['genes_sparse'].bias.data = torch.tensor(-self.threshold, dtype=torch.float32)
        self._modules['genes_sparse'].bias.data *= self._modules['genes_sparse'].weights.data
        
        # gMCSs activation layer
        self._modules['gmcs_sparse'].weights.data = torch.tensor([self.w_gmcs] * connections_layer_gmcs.shape[1], dtype=torch.float32)
        self._modules['gmcs_sparse'].bias.data = torch.tensor([0] * self.gmcs_dim, dtype=torch.float32)
        
        # Final layer
        self._modules['linear_layer'].weight.data = torch.tensor([[1]], dtype=torch.float32)  # shape: [1, 1]
        self._modules['linear_layer'].bias.data = torch.tensor([-1.5], dtype=torch.float32)
        
        # The gMCS connectivity encodes biological structure and is kept fixed during training
        for param in self.gmcs_sparse.parameters():
            param.requires_grad = False
            
        # ---- optional MLP input correction ----
        # A small shared MLP reads the full expression profile and adds a per-gene correction
        # to the pre-activation of the gene layer, allowing the network to capture cross-gene
        # context that the diagonal map cannot represent.
        #
        # Pre-activation formula:
        #   z = w (*) x + b  +  W2 · tanh( W1 · x + b1 ) + b2
        #   activity = sigmoid(z) ** 2
        #
        # W1: (mlp_hidden, n_genes)
        # W2: (n_genes, mlp_hidden)  — initialised to zero so training starts from the
        #                               same point as the diagonal-only model; gradients
        #                               reach W1 from the second update onwards.
        # With mlp_hidden=0 the MLP is absent and the gene layer is diagonal only.
        
        self.mlp_hidden = int(mlp_hidden)
        self.mlp_dropout = float(mlp_dropout)
        if self.mlp_hidden > 0:
            self.add_module('mlp_in', nn.Linear(self.gene_dim, self.mlp_hidden))
            self.add_module('mlp_act', nn.Tanh())
            self.add_module('mlp_drop', nn.Dropout(self.mlp_dropout)
                                        if self.mlp_dropout > 0 else nn.Identity())
            self.add_module('mlp_out', nn.Linear(self.mlp_hidden, self.gene_dim))
            nn.init.zeros_(self._modules['mlp_out'].weight)
            nn.init.zeros_(self._modules['mlp_out'].bias)
            print(f"[gMCS_Net] MLP correction active: hidden={self.mlp_hidden}, "
                  f"dropout={self.mlp_dropout:g}", flush=True)
            
        # ---- training objective settings ----
        self.lam = float(lam)
        self.delta_training = bool(delta_training)
        if self.lam > 0:
            print(f"[gMCS_Net] within-gene loss term active: lambda={self.lam:g}", flush=True)
        if self.delta_training:
            print("[gMCS_Net] delta training active: predictions are wild-type-corrected", flush=True)
        
   
    def select_criterion(self, criterion):
        """
        Return the loss function corresponding to criterion.
 
        Called once during __init__ and stored as self.criterion.
 
        Parameters
        ----------
            criterion: str
                'MSE' for mean squared error (nn.MSELoss), or 'MAE' for mean absolute error (nn.L1Loss).
 
        Returns
        -------
            torch.nn.Module
                The instantiated loss function.
 
        Raises
        ------
            ValueError
                If criterion is not 'MSE' or 'MAE'.
        """
        
        if criterion == 'MSE':
            return nn.MSELoss()
        elif criterion == 'MAE':
            return nn.L1Loss()
        else:
            raise ValueError("Invalid criterion. Please choose between 'MSE' and 'MAE'.")
    
    
    def input_layer(self, x):
        """
        Compute the pre-activation of the gene layer.
 
        With mlp_hidden=0:
            z = w (*) x + b (diagonal sparse map)
 
        With mlp_hidden > 0:
            z = w (*) x + b  +  W2 · tanh( W1 · x + b1 ) + b2
 
        The result z is passed through sigmoid(z) ** 2 in forward to produce gene activity values in [0, 1].
 
        Parameters
        ----------
            x: torch.Tensor
                Normalised expression of shape (batch_size, n_genes).
 
        Returns
        -------
            torch.Tensor
                Pre-activation values of shape (batch_size, n_genes).
        """

        z = self._modules['genes_sparse'](x)
        if getattr(self, 'mlp_hidden', 0) > 0:
            hidden = self._modules['mlp_act'](self._modules['mlp_in'](x))
            z = z + self._modules['mlp_out'](self._modules['mlp_drop'](hidden))
        return z
    
    def forward(self, x):
        """
        Forward pass: normalised expression profile → predicted essentiality score.
 
        Parameters
        ----------
            x: torch.Tensor
                Normalised expression of shape (batch_size, n_genes).
 
        Returns
        -------
            torch.Tensor
                Predicted essentiality scores of shape (batch_size,).
        """
        
        # Gene activation: sigmoid(pre-activation)^2
        genes_activity = self._modules['genes_sigmoid'](self.input_layer(x)) 
        genes_activity = genes_activity ** 2  
        
        # gMCS activation: fuzzy-OR over member genes within each gMCS
        gmcs_activity = self._modules['gmcs_sparse'](genes_activity)
        gmcs_activity = torch.sqrt(torch.clamp(gmcs_activity, min=1e-12))
        gmcs_activity = self._modules['gmcs_tanh'](gmcs_activity)
        
        min_activity = -torch.logsumexp(-self.T * gmcs_activity, dim=-1, keepdim = True) / self.T
        
        linear_output = self._modules['linear_layer'](min_activity)
        
        return linear_output.view(-1)
    

    def reweighted_loss(self, pred, target):
        """
        Compute the training loss with an optional within-gene interaction term.
 
        Base loss
        ---------
        criterion(pred, target) — MSE or MAE over all (gene, cell line) pairs.
        This term is dominated by the per-gene mean essentiality (~87 % of variance).
 
        Interaction term (when lam > 0)
        ------------------------------------
        Both prediction and target are centred by subtracting their per-gene mean
        across cell lines, then the criterion is applied to the residuals:
 
            L = criterion(P, Y) + lam * criterion(P - mean_gene(P), Y - mean_gene(Y))
 
        This second term penalises errors in the cell-line-specific component of
        essentiality. It requires pred and target to have shape
        (n_genes, n_cell_lines) so that mean(dim=1) averages over cell lines
        within each gene — the shape produced by predict_grid.
 
        Parameters
        ----------
            pred: torch.Tensor
                Predicted essentiality of shape (n_genes, n_cell_lines).
            target: torch.Tensor
                Measured essentiality of shape (n_genes, n_cell_lines).
 
        Returns
        -------
            torch.Tensor
                Scalar loss value.
        """

        loss = self.criterion(pred, target)
        lam = float(getattr(self, 'lam', 0.0))
        if lam > 0:
            loss = loss + lam * self.criterion(pred - pred.mean(dim=1, keepdim=True),
                                               target - target.mean(dim=1, keepdim=True))
        return loss

    def predict_grid(self, expression, cell_idx, gene_idx, delta=None):
        """
        Predict essentiality for a (genes x cell lines) sub-grid.
 
        For each (cell line, gene) pair, KNOCKOUT_SHIFT is subtracted from the
        gene's position in the expression profile to simulate silencing. The profiles
        are constructed on the fly, avoiding the need to materialise the full expanded
        expression matrix in memory.
 
        When delta mode is active (delta_training=True or delta=True), the
        unperturbed prediction of each cell line is subtracted from the knockout
        prediction, yielding the selective effect of the knockout. During training
        both terms remain in the autograd graph so gradients flow through them.
 
        Parameters
        ----------
            expression: torch.Tensor
                Normalised expression matrix of shape (n_cell_lines, n_genes), on the model's device.
            cell_idx: torch.LongTensor
                Indices of the cell lines to include in the grid.
            gene_idx: torch.LongTensor
                Indices of the genes to knock out (one column of the grid per gene).
            delta: bool or None
                Override for the delta mode. If None, self.delta_training is used.
                Pass False explicitly to obtain raw predictions at inference time
                regardless of how the model was trained.
 
        Returns
        -------
            torch.Tensor
                Predictions of shape (n_genes, n_cell_lines).
        """

        if delta is None:
            delta = bool(getattr(self, 'delta_training', False))

        x_wt = expression[cell_idx] # (C, n_genes)
        n_cells, n_genes = len(cell_idx), len(gene_idx)

        # Build double-indexed knockout profiles: one per (cell line, gene) pair
        x_ko = x_wt.unsqueeze(1).repeat(1, n_genes, 1) # (C, G, n_genes)
        pos = gene_idx.view(1, -1, 1).expand(n_cells, -1, 1)
        x_ko = x_ko.scatter_add(2, pos, torch.full(pos.shape, -self.shift,
                                                   dtype=x_ko.dtype, device=x_ko.device))

        pred = self(x_ko.reshape(-1, self.gene_dim)).view(n_cells, n_genes)
        
        if delta:
            pred = pred - self(x_wt).view(-1, 1)
        return pred.T # (n_genes, n_cell_lines)

