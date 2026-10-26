# Auxiliary functions shared by the R analysis scripts (sourced with source('./code/R/AuxFunctions.R')).
# They implement the fixed-threshold gMCS method used as a baseline for gMCS-Net (a gene
# is called expressed if it is above a per-cell-line threshold, by default the 2 % quantile
# of the expression of the most expressed gene of each gMCS, and it is predicted essential
# if it is the only expressed gene of some gMCS), and compute binary classification
# metrics from a confusion matrix.
# thMatrix requires the C++ routine max_col_sparse (Rcpp::sourceCpp('./code/R/max_col_sparse.cpp')).


########## Functions ##########

#### thMatrix ####

# Compute a per–cell-line expression threshold (quantile over a selected gene set).
# For each cell line (row of Expression):
#   1) Scale each gMCS (rows of gMCSs) by the cell's gene expression.
#   2) For each gMCS, pick the index of the gene with maximum scaled expression
#      (via the fast C++ routine `max_col_sparse`).
#   3) Take the 'prob' quantile of the expression values of the selected genes.
#   4) Broadcast this scalar threshold across all genes for that cell.
#
# Args:
#   Expression: numeric matrix [cells x genes]
#   gMCSs: (sparse) matrix mapping gMCSs to genes [gMCSs x genes]
#   prob: quantile probability in [0,1], default 0.02
#
# Returns:
#   Matrix [cells x genes] with a threshold per cell broadcast across columns.

thMatrix <- function(Expression, gMCSs, prob = 0.02) {
  
  th <- rep(NA, nrow(Expression))
  
  for (i in 1:nrow(Expression)) {
    
    # Expression of each gene in each gMCS; the 1e-8 term keeps zero-expression members as non-zeros
    gMCSS_expression_i <- t(t(gMCSs) * Expression[i,]) + gMCSs * 1e-8
    selectedGenes <- unique(max_col_sparse(t(gMCSS_expression_i)))
    
    # Quantile of expression restricted to the selected genes for this cell.
    th[i] <- quantile(Expression[i,selectedGenes], prob)
  }
  
  # Broadcast the per-cell threshold across all genes (columns)
  th_matrix <- matrix(th, ncol = 1, nrow = nrow(Expression)) %*% 
    matrix(1, nrow =1, ncol = ncol(Expression))
  
  return(th_matrix)
}


#### predictEssentiality ####

# Rule-based essentiality prediction from expressed-gene mask and gMCS structure.
# A gene is predicted essential in a cell if:
#   1) Within at least one gMCS, exactly ONE gene is expressed in that cell
#   2) The expressed gene corresponds to the column being evaluated.
#
# Args:
#   isExpressed: logical matrix [cells x genes] (TRUE if gene expressed)
#   gMCSs: (sparse) matrix [gMCS x genes] indicating gene membership per gMCS
#
# Returns:
#   Logical matrix [cells x genes] with predicted essentiality.

predictEssentiality <- function(isExpressed, gMCSs) {
  
  # Count of expressed genes per gMCS and per cell: [gMCSs x cells]
  numerOfExpressed <- gMCSs %*% t(isExpressed)

  predictedEssential <- matrix(F, 
                               nrow = nrow(isExpressed), 
                               ncol = ncol(gMCSs))
  for (i in 1:nrow(isExpressed)) {
    Keep <- numerOfExpressed[,i] == 1
    gMCSss_i <- gMCSs[Keep,,drop=FALSE]
    
    # The (single) expressed gene in those gMCSs is essential
    predictedEssential[i,(isExpressed[i,] & (colSums(gMCSss_i) > 0))] <- T 
  }
  
  return(predictedEssential)
}


#### get_metrics ####

# Compute standard binary classification metrics from a 2x2 confusion matrix:
#              Pred=Neg   Pred=Pos
#   True=Neg      TN         FP
#   True=Pos      FN         TP
#
# Args:
#   conf_mat: 2x2 table or matrix with counts in the order above.
#
# Returns:
#   Data frame with PPV, FDR, TPR, FNR, TNR, NPV, FPR, F1, Accuracy, MCC (rounded).

get_metrics <- function(conf_mat) {
  TP <- as.numeric(conf_mat[2, 2])
  FN <- as.numeric(conf_mat[2, 1])
  FP <- as.numeric(conf_mat[1, 2])
  TN <- as.numeric(conf_mat[1, 1])
  
  PPV <- TP / (TP + FP) # Precision (Positive Predictive Value)
  FDR <- FP / (TP + FP) # False Discovery Rate
  TPR <- TP / (TP + FN) # Recall / Sensitivity
  FNR <- FN / (TP + FN) # False Negative Rate
  TNR <- TN / (TN + FP) # Specificity
  NPV <- TN / (TN + FN) # Negative Predictive Value
  FPR <- FP / (FP + TN) # False Positive Rate
  F1 <- 2 * PPV * TPR / (PPV + TPR) # F1 Score
  ACC <- (TP + TN) / sum(conf_mat)  # Accuracy
  MCC <- ((TP*TN)-(FP*FN)) / (sqrt((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN))) # MCC  
  
  data.frame(PPV = round(PPV, 3),
             FDR = round(FDR, 3),
             TPR = round(TPR, 3),
             FNR = round(FNR, 3),
             TNR = round(TNR, 3),
             NPV = round(NPV, 3),
             FPR = round(FPR, 3),
             F1_Score = round(F1, 3),
             Accuracy = round(ACC, 3),
             MCC = round(MCC,3))
}

