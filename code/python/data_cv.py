# =========================
# Data loading for gMCS-Net
# =========================
 
"""
Loads and prepares all input data required to train and evaluate gMCS-Net.
 
Input files
-----------
    Expression.txt: Gene expression matrix (cell lines x genes).
    CRISPR.txt: Measured gene essentiality (cell lines x genes).
    gMCSs.txt: Genetic Minimal Cut Sets connectivity table.
    genes_index.txt: Ordered list of gene identifiers.
    cell_index.txt: Ordered list of cell line identifiers.
    fold_x_data.txt: Grouped cross-validation split assignments for fold x.
 
Data layout
-----------
Rather than materialising the full expanded (genes x samples) matrix up front, this module
returns the normalised expression and CRISPR matrices as tensors indexed by cell line, together
with the cell-line indices of each split. Knockout inputs are constructed on the fly per
minibatch by gMCS_Net.predict_grid, so batches are structured as
(block of genes) x (block of cell lines). This layout is required to compute meaningful
per-gene statistics within a batch and to obtain the wild-type prediction of each cell line.
 
Splits
------
fold_x_data.txt assigns a split label to every (cell line, gene) row, but the
grouped cross-validation design means every row of a given cell line carries the same label.
Splits are therefore recovered at cell-line level. The no_gene rows (one unperturbed
profile per cell line, target 0) are excluded when reading the split labels and are
handled separately by the model as the wild-type prediction.
"""

import os
import numpy as np
import pandas as pd
import torch
from statsmodels.robust.scale import mad


# =============================================================================
# Required functions
# =============================================================================

def _normalize_expression(expression):
    """
    Rank-normalise a gene expression matrix and standardise each cell line by its median and MAD.
 
    The normalisation proceeds in two steps:
 
    1. Rank normalisation within each cell line: the reference distribution is the set of
       per-gene medians across all cell lines. For each cell line, expression values are
       replaced by the sorted reference values, preserving the rank order of the original
       values. This makes the marginal distribution of every cell line identical to the
       reference distribution.
 
    2. Standardisation of each cell line: the values of each cell line are centred by
       subtracting the cell line's median and scaled by dividing by its MAD (plus a small
       constant of 0.1 to avoid division by zero).
 
    Parameters
    ----------
        expression: pandas.DataFrame
            Expression matrix (log2(TPM+1)) of shape (n_cell_lines, n_genes), with cell
            lines as rows and genes as columns.
 
    Returns
    -------
        numpy.ndarray
            Normalised expression matrix of shape (n_cell_lines, n_genes), dtype float64.
    """
    
    expression = expression.T # (n_genes, n_cell_lines)
 
    exp_matrix = expression.to_numpy()
    exp_median = np.median(exp_matrix, axis=1) # per-gene median across cell lines
    sorted_median = np.sort(exp_median)
 
    # Replace each cell line's values with the sorted medians, preserving rank order
    # (argsort of argsort gives the rank of every gene within the cell line)
    expression_norm = np.array([sorted_median[np.argsort(np.argsort(col))] for col in exp_matrix.T]).T
    expression_norm = expression_norm.T # back to (n_cell_lines, n_genes)
 
    # Standardise each cell line (row) by its own median and MAD
    expression_norm = pd.DataFrame(expression_norm)
    medians = expression_norm.median(axis=1)
    mads = expression_norm.apply(mad, axis=1) + 0.1 # MAD + epsilon to avoid division by zero
    expression_norm = (expression_norm.sub(medians, axis=0)).div(mads, axis=0)
 
    return expression_norm.values.astype(np.float64)


def _layer_connections(genes_id, gMCSss):
    """
    Build the two-layer sparse connectivity for the gMCS-Net structured layers.
 
    Layer 1 maps each gene to itself (identity connections for the gene activation layer).
    Layer 2 maps each gene to the gMCSs it participates in, as read from the gMCS table.
 
    Parameters
    ----------
        genes_id: pandas.DataFrame
            Table of gene identifiers; the first column holds the gene IDs in index order.
        gMCSss: pandas.DataFrame
            Binary membership table (n_gMCSs x n_genes) where a value of 1 at position
            (gMCS, gene) indicates that the gene is a member of that gMCS. Columns must
            follow the gene order of genes_id.
 
    Returns
    -------
        list of numpy.ndarray
            A two-element list [layer1, layer2]:
            - layer1: (n_genes, 2) array of gene-to-gene identity connections.
            - layer2: (n_edges, 2) array of (gMCS_label, gene_id) pairs for all memberships,
              with gMCS labels 'gMCS_1', 'gMCS_2', ... following the row order of gMCSss.
    """
    
    # ---- gene-gene (identity) connections ----
    n_genes = len(genes_id.iloc[:, 0])
    layer1 = pd.DataFrame(index=range(n_genes), columns=range(2))
    layer1.iloc[:, 0] = genes_id.iloc[:, 0].tolist()
    layer1.iloc[:, 1] = genes_id.iloc[:, 0].tolist()
     
    # ---- gene-gMCS connections ----
    rows, columns = np.where(gMCSss == 1) # Find positions where gMCSss matrix is 1
    layer2 = pd.DataFrame(np.vstack((rows, columns)).T) # Stack and transpose into a DataFrame
    genes = np.array(genes_id.iloc[:, 0]) # Retrieve gene names from genes_id
    layer2.iloc[:,1] = genes[columns] # Assign gene IDs to the second column
    layer2.iloc[:,0] = 'gMCS_' + (layer2.iloc[:,0] + 1).astype(str) # Assign gMCS identifiers (prefix "gMCS_" and 1-based index) to the first column
    
    # Convert DataFrames to NumPy arrays and return as a list
    layer_connections = [layer1.to_numpy(dtype='<U320'), layer2.to_numpy(dtype='<U320')]
     
    return layer_connections


def _generate_index(layer_connections, genes_index): 
    """
    Build integer index tables for gMCSs and genes from the layer-connection arrays.
 
    These index tables are consumed by gMCS_Net to construct the sparse weight
    matrices of the gMCS layer.
 
    Parameters
    ----------
        layer_connections: list of numpy.ndarray
            Output of _layer_connections: [layer1, layer2].
        genes_index: pandas.DataFrame
            Table of gene identifiers (same object passed to _layer_connections).
 
    Returns
    -------
        gMCS_index: pandas.DataFrame
            Two-column table mapping integer indices (column 0) to gMCS labels (column 1).
        genes_ind: pandas.DataFrame
            Two-column table mapping integer indices (column 0) to gene IDs (column 1).
    """
    
    genes_ind = pd.DataFrame({0: range(0, len(genes_index)), 1: genes_index.iloc[:,0]}) # Create a DataFrame mapping genes to indices
    layer2 = pd.DataFrame(layer_connections[1]) # Extract the second layer of connections (gene-to-gMCS relationships)
    unique_count = len(set(layer2.iloc[:, 0])) # Count unique gMCSs in the first column of layer2
    vector = ['gMCS_' + str(i) for i in range(1, unique_count+1)] # Generate gMCS labels in the format "gMCS_1", "gMCS_2", ...
    gMCS_index = pd.DataFrame({0: range(0, unique_count), 1: vector}) # Create a DataFrame mapping gMCSs to indices
    
    return gMCS_index, genes_ind


# =============================================================================
# Data
# =============================================================================

class CVData(object):
    """
    Container for all data required by a single cross-validation fold.
 
    Parameters
    ----------
        path_data: str
            Directory containing the input files listed in the module docstring.
        fold: int
            Cross-validation fold (1-5); selects fold_{fold}_data.txt.
        device: torch.device
            Device on which the expression and CRISPR tensors are stored.
 
    Attributes
    ----------
        genes_index: pandas.DataFrame
            Ordered table of gene identifiers, as read from genes_index.txt.
        cells_index: pandas.DataFrame
            Ordered table of cell line identifiers, as read from cell_index.txt.
        connections: list
            Sparse gene-to-gMCS connectivity built by _layer_connections.
        gMCS_index, genes_ind:
            Index structures for the sparse gMCS layer, built by _generate_index.
        path_data, fold, device:
            Arguments passed to the constructor (data directory, fold number 1-5 and
            torch device).
        threshold: numpy.ndarray
            Per-gene minimum of the normalised expression matrix, used to initialise
            the bias of the gene activation layer.
        expression: torch.Tensor
            Normalised expression matrix of shape (n_cell_lines, n_genes), on device.
        crispr: torch.Tensor
            Measured essentiality matrix of shape (n_cell_lines, n_genes), on device.
        crispr_np: numpy.ndarray
            Same essentiality matrix kept on the CPU for use by numpy-based routines.
        train_cells, validation_cells, test_cells: torch.LongTensor
            Row indices into expression/crispr for each split, on device.
        samples: pandas.DataFrame
            Full fold file as read from disk.
        n_genes, n_cells: int
            Dimensions of the expression matrix.
    """

    def __init__(self, path_data, fold, device):
        self.path_data = path_data
        self.fold = fold
        self.device = device

        # ---- load index tables and raw matrices ----
        # Edit the file names below if your data directory uses different naming conventions
        self.genes_index = pd.read_csv(os.path.join(path_data, 'genes_index.txt'), sep='\t', header=None)
        self.cells_index = pd.read_csv(os.path.join(path_data, 'cell_index.txt'), sep='\t', header=None)
        expression = pd.read_csv(os.path.join(path_data, 'Expression.txt'), sep=r'\s+', header=None)
        gMCSs = pd.read_csv(os.path.join(path_data, 'gMCSs.txt'), sep='\t')
        self.samples = pd.read_csv(os.path.join(path_data, 'fold_%d_data.txt' % fold), sep='\t')
        crispr_raw = pd.read_csv(os.path.join(path_data, 'CRISPR.txt'), sep=r'\s+', header=None)
        
        # Assign meaningful row and column labels for downstream indexing
        expression.index = self.cells_index[0].values
        expression.columns = self.genes_index.iloc[:, 0].values
        
        # Rank-normalise each cell line to the reference distribution, then centre and scale
        # each cell line by its median and MAD.
        # The per-gene minimum of the result initialises the bias of the gene activation layer.
        expression_norm = _normalize_expression(expression) # (n_cell_lines, n_genes)
        self.threshold = expression_norm.min(axis=0)
        
        # Build sparse gene-to-gMCS connectivity for the structured layers
        self.connections = _layer_connections(self.genes_index, gMCSs)
        self.gMCS_index, self.genes_ind = _generate_index(self.connections, self.genes_index)
        
        # Move expression and CRISPR matrices to the target device (both have rows in
        # cell_index.txt order and columns in genes_index.txt order)
        self.expression = torch.tensor(expression_norm.astype(np.float32), device=device)
        crispr = crispr_raw.values
        self.crispr_np = crispr                               
        self.crispr = torch.tensor(crispr.astype(np.float32), device=device)
        
        self.n_cells, self.n_genes = self.expression.shape
        
        # ---- recover split membership at cell-line level ----
        # The fold file lists one row per (cell line, gene) pair; every row belonging to the
        # same cell line carries the same group label. The no_gene rows are excluded here
        # and handled separately as wild-type predictions.
        cell_position = {c: i for i, c in enumerate(self.cells_index[0].values)}
        labelled = self.samples[self.samples['gene'] != 'no_gene']
        group_of_cell = labelled.groupby('cell_line')['group'].first()
        
        def cells_of(group):
            """Return a LongTensor of row indices for all cell lines in group."""
            names = group_of_cell[group_of_cell == group].index
            return torch.tensor([cell_position[c] for c in names], device=device)
        
        self.train_cells = cells_of('Train')
        self.validation_cells = cells_of('Validation')
        self.test_cells = cells_of('Test')

        print('[data_cv] fold %d | %d genes | cell lines: %d train, %d validation, %d test'
              % (fold, self.n_genes, len(self.train_cells), len(self.validation_cells), len(self.test_cells)))

    def all_genes(self):
        """Return a LongTensor containing every gene index in column order."""
        return torch.arange(self.n_genes, device=self.device)

    def targets(self, cell_idx, gene_idx):
        """
        Slice the CRISPR matrix and transpose it for use in the loss and metrics.
 
        Parameters
        ----------
            cell_idx: torch.LongTensor
                Indices of the selected cell lines.
            gene_idx: torch.LongTensor
                Indices of the selected genes.
 
        Returns
        -------
            torch.Tensor
                Measured essentiality of shape (n_genes, n_cell_lines).
        """
        return self.crispr[cell_idx][:, gene_idx].T

    def test_row_order(self):
        """
        Return the test-split rows in the order they appear in the fold file.
 
        The fold file lists one prediction per row. This method recovers that order
        for the test split so that output files match the expected row sequence.
 
        Returns
        -------
            cells: numpy.ndarray of int64
                Row index into expression/crispr for each test row.
            genes: numpy.ndarray of int64
                Column index for each test row (-1 for no_gene rows).
            is_wt: numpy.ndarray of bool
                True for rows corresponding to the unperturbed (wild-type) genotype.
        """

        cell_position = {c: i for i, c in enumerate(self.cells_index[0].values)}
        gene_position = {g: i for i, g in enumerate(self.genes_index.iloc[:, 0].values)}

        test = self.samples[self.samples['group'] == 'Test']
        is_wt = (test['gene'] == 'no_gene').values
        cells = test['cell_line'].map(cell_position).values.astype(np.int64)
        genes = test['gene'].map(lambda g: gene_position.get(g, -1)).values.astype(np.int64)
        return cells, genes, is_wt
    
    