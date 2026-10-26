# ==============================================================================
# Interpretability of the gene layer
# ==============================================================================
#
# Classifies the metabolic genes according to the activation inferred by the gene layer of a
# trained gMCS-Net model. A single fold is used: fold 2, the one with the lowest validation loss.
#
# Gene-layer pre-activation of gene g in a cell line with normalized expression profile x:
#   z_g = w_g * x_g + b_g + Delta_g(x)
#   Delta(x) = W2 · tanh( W1 · x + b1 ) + b2 (MLP correction, uses the whole expression profile)
# The gene activity is a monotone function of sigmoid(z_g); a gene is considered active when
# sigmoid(z_g) > 0.5, i.e. when z_g > 0.
# The knockout of gene g subtracts 5 (shift) from x_g: it changes both its own linear term and the
# input of the MLP.
#
# Inputs (in results/interpretability, exported from the fold-2 checkpoint):
#   expression_norm.csv: normalized expression [cell lines x genes]
#   genes_fold2.csv: per-gene ENSEMBL, SYMBOL, weight w and bias b
#   W1_fold2.csv, b1_fold2.csv, W2_fold2.csv, b2_fold2.csv: MLP parameters
#   data/gMCSs.txt, data/CRISPR.txt: gMCS matrix and DepMap essentiality (section 5)
#
# Outputs (printed to the console): gene classes, per-gene table of parameters, activation threshold
# and % of active cell lines, and the comparison of single-gene gMCSs with DepMap essentiality.
# ==============================================================================


########## Libraries ##########

library(matrixStats)


########## Parameters ##########

# All paths are relative to the gMCS-Net folder: run this script with it as the working directory
base_dir <- '.'
in_dir <- file.path(base_dir, 'results/interpretability')   # exported model parameters
fold <- 2
shift <- 5


########## 1. Data and model parameters ##########

X <- as.matrix(read.csv(file.path(in_dir, 'expression_norm.csv'), row.names = 1, check.names = FALSE)) # cell lines x genes

genes <- read.csv(file.path(in_dir, sprintf('genes_fold%d.csv', fold)))
w <- genes$w
b <- genes$b

W1 <- as.matrix(read.csv(file.path(in_dir, sprintf('W1_fold%d.csv', fold)), header = FALSE)) # hidden x genes
b1 <- read.csv(file.path(in_dir, sprintf('b1_fold%d.csv', fold)), header = FALSE)[[1]]
W2 <- as.matrix(read.csv(file.path(in_dir, sprintf('W2_fold%d.csv', fold)), header = FALSE)) # genes x hidden
b2 <- read.csv(file.path(in_dir, sprintf('b2_fold%d.csv', fold)), header = FALSE)[[1]]


########## 2. Pre-activation in wild type and after knockout ##########

# Wild type: z = w * x + b + Delta(x)
H <- W1 %*% t(X) + b1 # MLP hidden layer (hidden x cell lines)
Delta <- t(W2 %*% tanh(H) + b2) # MLP correction (cell lines x genes)
z_WT <- sweep(sweep(X, 2, w, '*'), 2, b, '+') + Delta

# Knockout of each gene g (only the activity of the knocked-out gene itself is needed).
# Subtracting 5 from x_g shifts the hidden layer by -5 * W1[, g]
z_KO <- X * NA
for (g in 1:ncol(X)) {
  Delta_KO  <- as.vector(W2[g, ] %*% tanh(H - shift * W1[, g]) + b2[g])
  z_KO[, g] <- w[g] * (X[, g] - shift) + b[g] + Delta_KO
}

# Size of the MLP correction in wild type
cat('Delta in wild type: median |Delta| =', round(median(abs(Delta)), 3),
    '| 99th percentile =', round(quantile(abs(Delta), 0.99), 3), '\n')


########## 3. Gene classes ##########

# always active (KO): active (z > 0) in every cell line in wild type AND after its own knockout
# always active: active in every cell line in wild type, but inactive in some cell line after knockout
# always inactive: inactive (z < 0) in every cell line in wild type
# standard: any other gene: active in some cell lines and inactive in others

gene_class <- rep('standard', ncol(X))
gene_class[colMins(z_WT) > 0] <- 'always active'
gene_class[colMins(z_WT) > 0 & colMins(z_KO) > 0] <- 'always active (KO)'
gene_class[colMaxs(z_WT) < 0] <- 'always inactive'
print(table(gene_class))

# Genes with negative weight (higher expression -> lower activity) whose activity crosses 0.5 in some cell line
crosses <- colMins(z_WT) < 0 & colMaxs(z_WT) > 0
cat('Negative weight:', sum(w < 0), '| negative weight and crosses 0.5:', genes$SYMBOL[w < 0 & crosses], '\n')


########## 4. Per-gene table ##########

# Activation threshold (z = 0) in normalised expression units: x* = -(b + Delta) / w
# Delta depends on the cell line; it is summarised by its median
Delta_med <- colMedians(Delta)

out <- data.frame(SYMBOL = genes$SYMBOL,
                  w = round(w, 3),
                  b = round(b, 3),
                  Delta_med = round(Delta_med, 3),
                  threshold = round(-(b + Delta_med) / w, 3),
                  pct_active_WT = round(100 * colMeans(z_WT > 0), 1),
                  pct_active_KO = round(100 * colMeans(z_KO > 0), 1),
                  class = gene_class,
                  negative_w_crosses = w < 0 & crosses)

for (cl in c('always inactive', 'always active (KO)')) {
  cat('\n', cl, ':', sort(out$SYMBOL[out$class == cl]), '\n')
}

# Genes discussed in the paper
print(out[out$SYMBOL %in% c('CYP1A2', 'MAT1A', 'MAT2A', 'MAT2B', 'TXN', 'TXN2',
                            'TNRC6B', 'ADSL', 'SHMT2', 'COX7B2'), ], row.names = FALSE)


########## 5. Single-gene gMCSs vs DepMap ##########

# gMCS matrix (rows = gMCSs, columns = ENSEMBL genes) and DepMap essentiality
gMCSs <- as.matrix(read.delim(file.path(base_dir, 'data/gMCSs.txt'), check.names = FALSE))
CRISPR <- as.matrix(read.delim(file.path(base_dir, 'data/CRISPR.txt'), header = FALSE))
genes_index <- read.delim(file.path(base_dir, 'data/genes_index.txt'), header = FALSE)
colnames(CRISPR) <- genes_index$V1

# Genes that form a gMCS on their own (order-1 gMCSs)
single_genes <- unique(colnames(gMCSs)[apply(gMCSs[rowSums(gMCSs) == 1, , drop = FALSE], 1, which.max)])

# Number of cell lines in which each gene is essential in DepMap (<= -0.6)
n_essential <- colSums(CRISPR[, single_genes] <= -0.6)
not_supported <- single_genes[n_essential < 10] # essential in fewer than 10 cell lines
supported <- single_genes[n_essential >= 10]

# How many of them are inferred to be active in every cell line even after their knockout?
always_on_KO <- genes$ENSEMBL[gene_class == 'always active (KO)']
cat('\nSingle-gene gMCSs:', length(single_genes),
    '| never essential:', sum(n_essential == 0),
    '| essential in < 10 cell lines:', length(not_supported), '\n')
cat('Always active after KO: not supported', sum(not_supported %in% always_on_KO), 'of', length(not_supported),
    '| rest', sum(supported %in% always_on_KO), 'of', length(supported), '\n')

# Single-gene gMCSs essential in all cell lines and in at least 1,080
cat('Essential in all cell lines:', sum(n_essential == nrow(CRISPR)),
    '| in at least 1080:', sum(n_essential >= 1080), '\n')
