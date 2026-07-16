
# =========================
# Imports
# =========================

import sys
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from statsmodels.robust.scale import mad
import shutil
import scipy.stats as ss # for spearman_corr
import wandb
import matplotlib.pyplot as plt
import seaborn as sns


def normalize_expression(expression):
    
    """
    Normalizes gene expression matrix to make values comparable across samples.

    The normalization process includes:
    1. Compute the median expression per gene and reconstruct a matrix that preserves the distribution of these medians across samples.
    2. Convert the matrix into a DataFrame to calculate, for each gene, its median and Median Absolute Deviation (MAD), with a small constant added to avoid division by zero.
    3. Standardize each gene's expression values by subtracting its median and dividing by its MAD.


        Parameters
        -----------
        expression: numpy.ndarray
            Gene expression matrix where rows represent genes and columns represent samples.
        
        
        Output
        -----------
        expression_normalized: numpy.ndarray
            Normalized expression matrix
        
    """
    
    expression = expression.T

    exp_matrix = expression.to_numpy()  
    expMedian = np.median(exp_matrix, axis=1)

    sexpMedian = np.sort(expMedian)
    expression_normalized = np.array([sexpMedian[np.argsort(np.argsort(col))] for col in exp_matrix.T]).T
    expression_normalized = expression_normalized.T
    
    expression_normalized = pd.DataFrame(expression_normalized)
           
    medians = expression_normalized.median(axis = 1)
    mads = expression_normalized.apply(mad, axis = 1) + 0.1
    expression_normalized = (expression_normalized.sub(medians, axis = 0)).div(mads, axis = 0)

    expression_normalized = pd.DataFrame(expression_normalized, columns=expression_normalized.columns, index=expression_normalized.index)
    expression_normalized = expression_normalized.values.astype(np.float64)
    
    return expression_normalized

def expand_and_KO(expression):
    
    """
    Expands a matrix so that it has as many columns as the original matrix had rows times columns.
    Then, for each corresponding row (gene) in each knockout experiment (each column), it subtracts the effect of the knockout on that gene.
    
    
        Parameters
        -----------
        expression: numpy.ndarray
            Gene expression matrix where rows represent genes and columns represent samples.
        
        
        Output
        -----------
        expanded_data: numpy.ndarray
            Expanded expression matrix simulating the effect of knockout experiments.
        
    """
    
    # Transpose the input matrix to switch rows and columns and get the number of rows (m) and columns (n)
    expression = expression.transpose()
    m, n = expression.shape
    
    expanded_data = np.repeat(expression, m, axis=1) # Expand the matrix by repeating each row m times across columns
    row_indices = np.tile(np.arange(m), n) # Create row indices (0 to m-1 repeated n times)
    col_indices = np.repeat(np.arange(n) * m, m) + row_indices # Create column indices by shifting indices to match expanded layout
    expanded_data[row_indices, col_indices] -= 5 # Subtract value from the corresponding indices to simulate knockout effects
    
    return expanded_data

def layer_connections(genes_id, gMCSss):
    
    """
    Generates two layers of connections: 
        1. Gene-to-gene connections. 
        2. Gene-to-gMCS (genetic Minimal Cut Set) connections. 
    
        Parameters
        -----------
        genes_id: pandas.DataFrame
            A DataFrame containing gene identifiers in the first column.
            
        gMCSss: numpy.ndarray
            A binary matrix indicating gene involvement in different gMCSs. 
            Rows represent gMCSs, and columns represent genes (1 indicates involvement).
        
        
        Output
        -----------
        layer_connections : list of numpy.ndarrays
            A list containing two arrays:
                - Layer 1: Gene-to-gene connections.
                - Layer 2: Gene-to-gMCS connections.
        
    """
    #### gene-gene connections ####
    rows = len(genes_id.iloc[:, 0]) # Number of genes
    layer1 = pd.DataFrame(index=range(rows), columns=range(2))
    layer1.iloc[:,0] = genes_id.iloc[:, 0].tolist() # Assign gene IDs to column 0
    layer1.iloc[:,1] = genes_id.iloc[:, 0].tolist() # Duplicate gene IDs in column 1
     
    #### gene-gMCS connections #### 
    rows, columns = np.where(gMCSss == 1) # Find positions where gMCSss matrix is 1
    layer2 = pd.DataFrame(np.vstack((rows, columns)).T) # Stack and transpose into a DataFrame
    genes = np.array(genes_id.iloc[:, 0]) # Retrieve gene names from genes_id
    layer2.iloc[:,1] = genes[columns] # Assign gene IDs to the second column
    layer2.iloc[:,0] = 'gMCS_' + (layer2.iloc[:,0] + 1).astype(str) # Assign gMCS identifiers (prefix "gMCS_" and 1-based index) to the first column
    
    # Convert DataFrames to NumPy arrays and return as a list
    layer_connections = [layer1.to_numpy(dtype='<U320'), layer2.to_numpy(dtype='<U320')]
     
    return layer_connections

def prepare_data(samples_file, combined_data):
    
    """
    Prepares training, validation, and test datasets from sample metadata and feature data. 
    
        Parameters
        -----------
        samples_file: pandas.DataFrame
            A DataFrame containing sample metadata, including a 'group' column indicating 
            whether a sample belongs to 'Train', 'Validation', or 'Test' and an 'essentiality' column with labels.
            
        combined_data: numpy.ndarray
            A 2D NumPy array where rows represent features and columns represent samples.
        
        
        Output
        -----------
        tuple
            A tuple containing three datasets (train_data, validation_data, test_data), 
            where each dataset is a tuple (features, labels) in PyTorch Tensor format. 
        
    """
    
    # Function to extract features and labels based on sample group
    def extract_data(group):
        indices = samples_file.index[samples_file['group'] == group]  # Get sample indices
        features = torch.tensor(combined_data[:, indices].T, dtype=torch.float32)  # Extract and transpose features
        labels = torch.tensor(samples_file.loc[indices, 'essentiality'].values, dtype=torch.float32)  # Extract labels
        return features, labels

    # Extract train, validation, and test datasets
    train_data = extract_data('Train')
    validation_data = extract_data('Validation')
    test_data = extract_data('Test')
    
    return (train_data, validation_data, test_data)

def generate_index(layer_connections, genes_index):
    
    """
    Generates index mappings for gMCSs and genes from layer connections.
    
        Parameters
        -----------
        layer_connections: list of numpy.ndarrays
            A list containing two layers of connections:
                - layer_connections[0]: Gene-to-gene connections (not used in this function).
                - layer_connections[1]: Gene-to-gMCS connections.
                
        genes_index: pandas.DataFrame
            A DataFrame containing gene identifiers.
        
        
        Output
        -----------
        tuple
        - gMCS_index: pandas.DataFrame
                      A DataFrame mapping gMCS names to their respective indices.
        - genes_ind: pandas.DataFrame
                     A DataFrame mapping gene names to their respective indices.
        
    """
    
    genes_ind = pd.DataFrame({0: range(0, len(genes_index)), 1: genes_index.iloc[:,0]}) # Create a DataFrame mapping genes to indices
    layer2 = pd.DataFrame(layer_connections[1])  # Extract the second layer of connections (gene-to-gMCS relationships)
    unique_count = len(set(layer2.iloc[:, 0])) # Count unique gMCSs in the first column of layer2
    vector = ['gMCS_' + str(i) for i in range(1, unique_count+1)] # Generate gMCS labels in the format "gMCS_1", "gMCS_2", ...
    gMCS_index = pd.DataFrame({0: range(0, unique_count), 1: vector}) # Create a DataFrame mapping gMCSs to indices
    
    return gMCS_index, genes_ind

def create_data_loaders(train_data, validation_data, batch_size, device):
    
    """
    Creates PyTorch DataLoaders for training and validation datasets.
    
        Parameters
        -----------
        train_data: tuple (torch.Tensor, torch.Tensor)
            A tuple containing training features and labels.
            
        validation_data: tuple (torch.Tensor, torch.Tensor)
            A tuple containing validation features and labels.
        
        batch_size: int
            The batch size for DataLoaders.
        
        device: torch.device
            The device (CPU or GPU) where tensors should be allocated.
        
        
        Output
        -----------
        tuple
        - train_loader: DataLoader 
                        DataLoader for training data.
        - val_loader: DataLoader
                      DataLoader for validation data.
        
    """
    
    # Unpack training and validation data
    train_feature, train_label = train_data
    val_feature, val_label = validation_data
    
    # Ensure labels are properly shaped (N, 1)
    train_label = train_label.view(-1, 1)
    val_label = val_label.view(-1, 1)
    
    # Move labels to the specified device (features are moved later when used)
    train_label_gpu = train_label.to(device, non_blocking=True)
    val_label_gpu = val_label.to(device, non_blocking=True).detach()
    
    # Display dataset sizes
    print("\nTraining samples: ", train_label_gpu.shape[0])
    print("Val samples: ", val_label_gpu.shape[0])
    print('-----------------')
    
    # Create TensorDatasets
    train_loader = DataLoader(TensorDataset(train_feature, train_label), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_feature, val_label), batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

def select_optimizer(opt_name, model, learning_rate, momentum=None):
    
    """
    Selects and returns an optimizer for the model.
    
        Parameters
        -----------
        opt_name: str
            Name of the optimizer ('sgd', 'adam').

        model: torch.nn.Module
            The PyTorch model whose parameters will be optimized.
            
        learning_rate: float
            The learning rate for the optimizer.
            
        momentum:  float, optional (default=None)
            Momentum value (only applicable for SGD).
        
        
        Output
        -----------
        optimizer: torch.optim.Optimizer
            The selected optimizer.
        
        
        Raises
        -----------
        ValueError 
            If the optimizer name is not recognized.
        
    """
    
    optimizers = {
        'sgd': torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum),
        'adam': torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.99), eps=1e-5)
    }
    
    if opt_name not in optimizers:
        raise ValueError(f"Invalid optimizer name '{opt_name}'. Choose from {list(optimizers.keys())}.")
    
    print(f"Selected optimizer: {opt_name} | Learning rate: {learning_rate} | Momentum: {momentum if 'momentum' in optimizers[opt_name].defaults else 'N/A'}")
    
    return optimizers[opt_name]

def pearson_corr(x, y): 
    
    """
    Computes the Pearson correlation coefficient between two tensors.

        Parameters
        -----------
        x: torch.Tensor
            First input tensor.
            
        y: torch.Tensor
            Second input tensor.
    
        Output
        -----------
        pearson: torch.Tensor
            Pearson correlation coefficient.
     
        Raises
        -----------
        ValueError 
            If x and y have different shapes.

        Notes
        -----------
        The Pearson correlation is given by:
    
             r = Σ [(x - mean(x)) * (y - mean(y))] / [ ||x - mean(x)|| * ||y - mean(y)|| ]
    
        If x or y has zero variance, the denominator will be clamped to avoid division by zero.
     
    """
    
    if x.shape != y.shape:
       raise ValueError("Input tensors x and y must have the same shape.")
    
    xx = x - torch.mean(x)
    yy = y - torch.mean(y)
    pearson = torch.sum(xx*yy) / (torch.norm(xx, 2)*torch.norm(yy,2))
    
    return pearson

def spearman_corr(x, y): 
    
    """
    Computes the Spearman rank correlation coefficient between two tensors.
    
        Parameters
        -----------
        x: torch.Tensor or np.ndarray
            First input tensor or numpy array.
            
        y: torch.Tensor or np.ndarray
            Second input tensor or numpy array.
        
        
        Output
        -----------
        spearman: torch.Tensor
            Spearman rank correlation coefficient.
        
        
        Raises
        ----------
        ValueError 
            If x and y have different shapes. 
        
    """
    
    if x.shape != y.shape:
        raise ValueError("Input tensors x and y must have the same shape.")
    
    # Rank the values in x and y using scipy's rankdata
    spearman = pearson_corr(torch.from_numpy(ss.rankdata(x)*1.),torch.from_numpy(ss.rankdata(y)*1.))
    
    return spearman
    
def plot_real_vs_pred(title, pred, labels, spear_cor, pear_cor, mcc, path):
    
    """
    Creates a scatter plot of predicted vs real values, displays correlation coefficients and inside a legend, and saves the plot as a PNG file in the specified path. 
    
        Parameters
        -----------
        title : str
            Title for the plot.
            
        pred : torch.Tensor
            Tensor containing the predicted values.
            
        labels : torch.Tensor
            Tensor containing the real values.
            
        spear_cor : float
            Spearman correlation coefficient.
            
        pear_cor : float
            Pearson correlation coefficient.
            
        mcc : float
            Matthews correlation coefficient.
            
        path : str
            Path to save the plot as a PNG file.
        
        Notes
        -----
        The plot will display the relationship between the predicted values and real values, and includes the Spearman, Pearson, and MCC coefficients in the legend.
    
    """
    
    # Ensure pred and labels are tensors and have the same shape
    if not isinstance(pred, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise TypeError("pred and labels must be torch tensors")
    if pred.shape != labels.shape:
        raise ValueError("pred and labels must have the same shape")
    
    # Move tensors to CPU and convert to numpy
    pred_cpu = pred.detach().cpu().numpy()
    labels_cpu = labels.detach().cpu().numpy()
    
    # Calculate max and min values for axis limits
    max_value = max(np.max(pred_cpu), np.max(labels_cpu))
    min_value = min(np.min(pred_cpu), np.min(labels_cpu))
    abs_max = max(abs(max_value), abs(min_value))
    
    # Set up the plot
    plt.figure(figsize=(10,10))
    plt.xlabel('Predicted Values', fontsize=14)
    plt.ylabel('Real Values', fontsize=14)
    plt.title(title, fontsize=16)
    plt.xticks(fontsize=14, rotation=0)
    plt.yticks(fontsize=14, rotation=0)
    plt.xlim(-abs_max, abs_max)
    plt.ylim(-abs_max, abs_max)
    
    # Scatter plot with regression line
    sns.regplot(x=pred_cpu, y=labels_cpu, scatter_kws={'alpha':0.1})
    
    # Add legend with correlation values
    plt.legend([f'spear_cor: {spear_cor:.3f}, pear_cor: {pear_cor:.3f}, mcc: {mcc:.3f}'],
               loc='upper left', fontsize=10, frameon=True)
    
    # Adjust layout for tight spacing
    plt.tight_layout()
    
    # Save the plot and display it
    plt.savefig(path)
    plt.show()
    
    # Close the plot to release memory
    plt.close()




