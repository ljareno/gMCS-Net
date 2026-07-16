
# =========================
# Imports
# =========================

import pandas as pd
import numpy as np
import util
from util import *
import torch


# =========================
# Predictions function
# =========================

def load_and_predict(best_model, expr_norm_expanded):
    
    """
    Load a saved PyTorch model and run predictions on a (num_samples x num_features) array.

    Args:
        best_model (str): Path to a .pt file saved via torch.save(self, path).
        expr_norm_expanded (np.ndarray): Input features. Must be a NumPy array.

    Returns:
        torch.Tensor or None: Predictions as a tensor on the current device, or None on error.
    
    """

    try:
        # Load the serialized model and set to evaluation mode
        model = torch.load(best_model)
        model.eval()  # Disable dropout/batchnorm updates, etc.
        print("Model loaded successfully.")

        # Validate/convert input features
        if isinstance(expr_norm_expanded, np.ndarray):
            input_tensor = torch.from_numpy(expr_norm_expanded).float()
        else:
            raise ValueError("Input must be a numpy.ndarray")
        
        # Ensure model and inputs are on the same device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        input_features = input_tensor.to(device)
        
        # Run inference without gradient tracking
        with torch.no_grad():
            predictions = model(input_features)
        print("Predictions computed successfully.")
        return predictions
    
    except Exception as e:
        print(f"Error loading model or running predictions: {e}")
        return None


# =========================
# Paths and data
# =========================

parent_dir = 'D:/Laura/gMCS-Net'
path_data = f'{parent_dir}/data'

SLKB = pd.read_csv(f'{path_data}/SLKB_calculated_scores.csv', header=0)
SLKB = SLKB.iloc[:, 1:]

cell_lines_SLKB = [
    'ACH-000956', 'ACH-000219', 'ACH-000681', 'ACH-000756', 'ACH-000801',
    'ACH-000632', 'ACH-001524', 'ACH-000915', 'ACH-000995', 'ACH-000551',
    'ACH-001554', 'ACH-000881', 'ACH-000022', 'ACH-000307'
]

cell_index_toy = pd.read_csv(f'{path_data}/cell_index.txt', header=None, sep='\t')
genes_index_toy = pd.read_csv(f'{path_data}/genes_index.txt', header=None, sep='\t')
expr = pd.read_csv(f'{path_data}/Expression.txt', header=None, sep='\t')
CRISPR = pd.read_csv(f'{path_data}/CRISPR.txt', header=None, sep='\t')

model_dir = f'{parent_dir}/results/SLKB'
best_model = f'{model_dir}/gMCS_Net_LELO_SLKB_model.pt'


# =========================
# SLKB matching experiments
# =========================
# Remove specific cell lines and sort by cell_line_origin for consistency
cell_lines_to_remove = ['293T', 'HELA', 'MEWO', 'PC9', 'RPE1']
SLKB = SLKB[~SLKB['cell_line_origin'].isin(cell_lines_to_remove)]
SLKB = SLKB.sort_values(by='cell_line_origin')

# Keep only SLKB rows where both genes are present in the toy gene index
SLKB_filtered = SLKB[
    SLKB['gene_1'].isin(genes_index_toy[1]) & SLKB['gene_2'].isin(genes_index_toy[1])
]
SLKB_filtered = SLKB_filtered.reset_index(drop= True)
SLKB_filtered.to_csv(f'{parent_dir}/results/LELO/SLKB_filtered.csv', index=False)


# =========================
# Expression: filter by SLKB cell lines
# =========================

# Map desired SLKB cell lines to toy cell indices
cell_to_index = {line: idx for idx, line in enumerate(cell_index_toy[0])}
indices = np.array([cell_to_index.get(line, None) for line in cell_lines_SLKB])

# Select expression rows for those indices
expr_slkb = expr.loc[indices, :]

# Name rows/cols for readability
expr_slkb.index = cell_lines_SLKB
expr_slkb.columns = genes_index_toy[1]


# =========================
# Normalization
# =========================
expr_slkb_norm = pd.DataFrame(normalize_expression(expr_slkb))
expr_slkb_norm.index = cell_lines_SLKB
expr_slkb_norm.columns = genes_index_toy[1]


# =========================
# Feature construction for model input
# =========================
expr_slkb_norm = expr_slkb_norm.T

# Number of experiments per cell line (how many SLKB rows per line)
SLKB_table = SLKB_filtered['cell_line_origin'].value_counts(sort=False)
SLKB_table = SLKB_table.sort_index()
SLKB_table = SLKB_table.to_numpy()
SLKB_table_names = cell_lines_SLKB

# Expand column names by repeating each cell line according to its experiment count
lineas_repetidas = np.concatenate([np.repeat(lin, n) for lin, n in zip(SLKB_table_names, SLKB_table)])

# Match repeated names to column indices in the normalized matrix
indices = [expr_slkb_norm.columns.get_loc(col) for col in lineas_repetidas if col in expr_slkb_norm.columns]

# Subset features to repeated columns (experiments)
features_slkb = expr_slkb_norm.iloc[:, indices]
features_slkb.index = genes_index_toy[1]

# Optional: save intermediate features
#df = pd.DataFrame(features_slkb, columns=genes_index_toy[1])
#df.to_csv("D:/Laura/gMCS-EssNet/data/toy_example/no_NA/four_genes/features_SLKB.txt", sep="\t", index=False, float_format="%.6f")

# Apply single-gene KO penalties (-5) in columns corresponding to experiments where that gene is KO
for gen in genes_index_toy[1]:
    
    # Find SLKB experiment rows where 'gen' is knocked out (as gene_1 or gene_2)
    filas_ko = np.where((SLKB_filtered['gene_1'] == gen) | (SLKB_filtered['gene_2'] == gen))[0]
    # Find the feature row index for the gene
    fila_matriz = np.where(features_slkb.index == gen)[0]
    
    # Subtract penalty where applicable
    if len(fila_matriz) > 0 and len(filas_ko) > 0:
        features_slkb.iloc[fila_matriz, filas_ko] -= 5

# Optional exports
#features_slkb.to_csv('D:/Laura/gMCS-EssNet/data/toy_example/no_NA/four_genes/features_slkb.txt', sep=' ', index=False)
#input_features = pd.read_csv(f"{path_data}/features_slkb_gene2.txt", delim_whitespace=True, header = None)

# Prepare final model inputs
features_slkb.columns = range(len(features_slkb.columns))
features_slkb = features_slkb.reset_index(drop = True)
features_slkb = np.array(features_slkb).astype(np.float64)

# Concatenate with the transposed normalized expression (genes x samples)
features_slkb = np.concatenate((features_slkb, expr_slkb_norm), axis = 1)

# Transpose to (num_samples x num_features) for the model
features_slkb = features_slkb.T

# =========================
# Predict and save
# =========================
double_ko_pred = load_and_predict(best_model, features_slkb)
double_ko_pred_np = double_ko_pred.cpu().numpy()
np.savetxt(f'{parent_dir}/results/LELO/slkb_predictions.txt', double_ko_pred_np, delimiter=" ")










