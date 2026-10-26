<!-- PROJECT INTRODUCTION -->
<a id="top"></a>

<h1 align="center">gMCS-Net</h1>

<p style="text-align: center;">
An interpretable fuzzy neural network to predict context-specific essential genes.
<br><br>
<i>Authors: Laura Jareño, Luca Sára Pusztaházi, Naroa Barrena, Francisco J. Planes, Orsolya Csiszár, Angel Rubio</i>
<br><br>
<a href="https://github.com/ljareno/gMCS-Net/issues">Request Feature</a>
</p>


<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about-the-project">About the Project</a></li>
    <li><a href="#model-overview">Model overview</a></li>
    <li><a href="#repository-structure">Repository structure</a></li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#environment-setup">Environment setup</a></li>
      </ul>
    </li>
    <li>
      <a href="#training-and-prediction">Training and prediction</a>
      <ul>
        <li><a href="#required-input-files">Required input files</a></li>
        <li><a href="#expression-normalization">Expression normalization</a></li>
        <li><a href="#training">Training</a></li>
        <li><a href="#prediction">Prediction</a></li>
        <li><a href="#main-default-configuration">Main default configuration</a></li>
        <li><a href="#hyperparameter-search">Hyperparameter search</a></li>
      </ul>
    </li>
    <li><a href="#downstream-analyses">Downstream analyses in R</a></li>
    <li><a href="#gimme-imat">Context-specific metabolic models (GIMME and iMAT)</a></li>
    <li><a href="#slkb">Synthetic Lethality Knowledge Base (SLKB)</a></li>
    <li><a href="#paper">Paper</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

---


<!-- ABOUT THE PROJECT -->

<a id="about-the-project"></a>

# About the Project

<p align="center"><img src="images/network.png" width="700" alt="gMCS-Net structure"></p>

<p align="justify">
gMCS-Net is an interpretable fuzzy neural network for predicting context-specific gene essentiality in cancer. The framework integrates the mechanistic structure of genetic Minimal Cut Sets (gMCSs) with large-scale gene-expression and CRISPR-Cas9 essentiality data, combining metabolic knowledge with data-driven learning. 
</p>

<p align="justify">
gMCS-Net is evaluated under grouped 5-fold cross-validation by cell lines, ensuring that test cell lines are unseen during training. On unseen cancer cell lines, the model achieved a Positive Predictive Value (PPV) of 0.926 compared with 0.508 for the fixed-threshold mechanistic approach, while reaching performance comparable to XGBoost. The model can also be applied to double-gene perturbations. In the accompanying manuscript, gMCS-Net double-knockout predictions improve the recovery of experimentally supported synthetic-lethality signals reported in the Synthetic Lethality Knowledge Base (SLKB), even though the model is trained on single-gene perturbations. 
</p>


<p align="right">(<a href="#top">back to top</a>)</p>


<!-- MODEL OVERVIEW -->
<a id="model-overview"></a>

# Model overview

The gMCS-Net architecture is organized into four main stages:

1. **Genes activation layer.** For each gene, normalized expression is transformed using a gene-specific affine mapping. A small MLP reads the complete expression profile and adds a per-gene correction, allowing the activity of a gene to depend on the broader transcriptional background. A sigmoid maps the resulting pre-activation to a continuous activity level between 0 and 1.
2. **gMCSs activation layers.** Gene activities are squared and aggregated through the fixed gene-to-gMCS connectivity, followed by square-root and hyperbolic-tangent transformations. This differentiable operation represents the principle that a gMCS remains active when at least one of its member genes is active.
3. **Least active gMCS.** The activities of all gMCSs are combined using a smooth minimum, approximating the requirement that all essential metabolic functions remain active.
4. **Final layer.** A final trainable linear layer maps the aggregated signal to the DepMap essentiality scale.


## Gene perturbation and wild-type reference

Gene knockouts are simulated by subtracting a fixed shift of `5.0` from the normalized expression of the targeted gene, while leaving the rest of the expression profile unchanged. The corresponding unperturbed expression profile is used as the wild-type reference. 

Predictions are expressed relative to this wild-type baseline by subtracting the wild-type output from the knockout prediction. This correction is incorporated during training, so the model learns knockout-specific effects relative to the unperturbed state. 

## Training objective

The training objective combines the overall prediction error with a gene-centered component: 

```text
L = MSE(P, E) + lambda * MSE(P - mean_gene(P), E - mean_gene(E))
```

where `P` and `E` denote predicted and experimental essentiality, respectively, and `lambda = 5`. 

<p align="right">(<a href="#top">back to top</a>)</p>


<!-- Repository structure -->

<a id="repository-structure"></a>

# Repository structure

```text
gMCS-Net/
├── code/
│   ├── python/        gMCS-Net model, training, prediction and SLKB analyses
│   ├── R/             cross-validation split, baselines, metrics and figures
│   └── GIMME_iMAT/    context-specific metabolic models used for comparison (MATLAB)
├── data/              input data (see Required input files)
└── results/
    ├── cross-validation/   gMCS-Net checkpoints, metrics and test predictions
    │   └── sd2 ... sd7/    one folder per knockout shift (2 to 7); sd5 is the final model
    ├── XGBoost/            XGBoost predictions (written by metrics.R)
    ├── linear_models/      Lasso and ElasticNet predictions (written by linear_models.R)
    ├── GIMME_iMAT/         GIMME and iMAT growth ratios and their evaluation
    ├── SLKB/               SLKB scores predicted by the KAN models
    └── weights_bias/       gene-layer and MLP parameters of the fold-2 model
```

**All paths in the code are relative to the `gMCS-Net` folder.** Run the R scripts, `Supp_normalization.py` and the SLKB notebook with `gMCS-Net` as the working directory (for example, `setwd("path/to/gMCS-Net")` in R). The training and prediction scripts in `code/python/` and the scripts in `code/GIMME_iMAT/` find the repository from their own location, so they can be run from any folder.

### `code/python/`

The core Python workflow is organized around four scripts: 

* [`data_cv.py`](code/python/data_cv.py): loads the expression, CRISPR, gMCS and cross-validation data; normalizes gene expression; and identifies the training, validation, and test cell lines for each fold. 

* [`neural_network.py`](code/python/neural_network.py): defines the gMCS-Net architecture, simulates gene knockouts, performs fuzzy gMCS aggregation, computes wild-type referenced predictions, and implements the training objective. 

* [`train.py`](code/python/train.py): trains one grouped cross-validation fold and supports hyperparameter grid search, early stopping, multiple random seeds and optional Weights & Biases logging. 

* [`predict.py`](code/python/predict.py): loads a trained checkpoint and generates raw and wild-type-corrected predictions for the test split. 

Additional Python components: 

* [`sparseLinearNew.py`](code/python/sparseLinearNew.py): sparse linear layer used by the biologically structured parts of the network. 

* [`train_tasks.py`](code/python/train_tasks.py): same training procedure as `train.py`, using the gMCSs of all 57 Human-GEM metabolic tasks (`data/tasks/`) instead of only those of biomass production.

* [`doble_ko_SLKB.py`](code/python/doble_ko_SLKB.py): double-knockout predictions of the trained models for the gene pairs and cell lines of SLKB.

* [`SLKB_KAN_real_and_predSingles_OUTLIER_INCLUDED-with-gMCS-analysis.ipynb`](code/python/SLKB_KAN_real_and_predSingles_OUTLIER_INCLUDED-with-gMCS-analysis.ipynb): trains and evaluates the interpretable MultKAN models used to assess synthetic-lethality signals from SLKB using single-knockout essentiality and gMCS-Net-predicted double-knockout essentiality.

* [`Supp_normalization.py`](code/python/Supp_normalization.py): supplementary figure of the expression of three example genes before and after normalization.

### `code/R/`

Downstream statistical analysis and figure-generation scripts (see [Downstream analyses in R](#downstream-analyses)).

### `code/GIMME_iMAT/`

MATLAB and Python scripts that build GIMME and iMAT context-specific metabolic models for every cell line and compare their knockout predictions with gMCS-Net (see [Context-specific metabolic models](#gimme-imat)). 

<p align="right">(<a href="#about-the-project">back to top</a>)</p>


<!-- GETTING STARTED -->

<a id="getting-started"></a>

# Getting Started


<!-- PREREQUISITES -->

<a id="prerequisites"></a>

## Prerequisites

Recommended setup: 

* Python 3.9
* PyTorch 2.1.0
* CUDA-compatible GPU for training (CPU execution is also supported, but will be slower)
* NumPy
* pandas
* SciPy
* statsmodels
* scikit-learn
* matplotlib
* tqdm
* `torch-scatter` / `torch-sparse` compatible with the installed PyTorch/CUDA version
* Weights & Biases (`wandb`) is optional

Additional software for the downstream analyses:

* **SLKB notebook:** `pykan`, `torch`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`.
* **R scripts:** R with `tidyverse`, `readxl`, `Matrix`, `Rcpp`, `ggplot2`, `mltools`, `glmnet`, `preprocessCore`, `xgboost`, `ROCR`, `matrixStats`, `ComplexHeatmap`, `circlize`, `RColorBrewer`, `scales`, `clusterProfiler` and `org.Hs.eg.db`. `preprocessCore`, `ComplexHeatmap`, `clusterProfiler` and `org.Hs.eg.db` are installed from Bioconductor.
* **GIMME and iMAT:** MATLAB with the COBRA Toolbox, the RAVEN Toolbox, Gurobi and the Parallel Computing Toolbox.


<!-- ENVIRONMENT SETUP -->

<a id="environment-setup"></a>

## Environment setup

**1.** Create and activate a conda environment called `gMCS-Net` using `python=3.9`

```bash
conda create --prefix PATH_TO_SAVE_ENVIRONMENT/gMCS-Net python=3.9
conda activate PATH_TO_SAVE_ENVIRONMENT/gMCS-Net
```   

<p style="text-align: justify;"><b>2.</b> Install the CUDA Toolkit. Choose a version that is compatible with your PyTorch and PyTorch Sparse installation; the most recent CUDA version is not necessarily required. Available versions can be found at https://anaconda.org/nvidia/cuda-toolkit</p>

```bash
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit 
```
  * Tip: to verify your CUDA version ```nvcc --version```

**3.** Install PyTorch and PyTorch Sparse

  * <p style="text-align: justify;"> Depending on the specifications of your machine and cuda-toolkit installed, run appropriate command to install PyTorch. The installation command line can be found in https://pytorch.org/get-started/locally/ or https://pytorch.org/get-started/previous-versions/</p>

  For cuda 11.8 and linux/windows OS...

   ```bash
  pip install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=11.8 -c pytorch -c nvidia
  ```

<p style="text-align: justify;"><b>4.</b> After PyTorch install <a href="https://pypi.org/project/torch-sparse/">PyTorch Sparse</a> (make sure you install it for the correct PyTorch version)

  ```bash
  pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cu118.html 
  ```

  For other versions...
  ```bash
  pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-${PYTORCH_VERSION}+${CUDA}.html
  ```
  where `${PYTORCH_VERSION}` should be replaced by your version of PyTorch and `${CUDA}` should be replaced by `cpu`, `cu116`, `cu117`, etc. depending on your PyTorch installation.

**5.** Install the remaining dependencies
  ```bash
  pip install numpy==1.26.0 pandas scipy statsmodels scikit-learn matplotlib tqdm wandb
  ```

<p><b>After setting up the conda virtual environment, make sure to activate the environment before executing gMCS-Net scripts.</b></p>

<p align="right">(<a href="#about-the-project">back to top</a>)</p>


<!-- TRAINING AND PREDICTION  -->

<a id="training-and-prediction"></a>

# Training and prediction

By default, `train.py` and `predict.py` read input data from the repository's `data/` directory and save cross-validation outputs to `results/cross-validation/`. These paths can be modified using the `--data` and `--output` options. 

The trained models of the manuscript are provided in `results/cross-validation/sd2` to `sd7`, one folder per knockout shift (`--shift 2` to `--shift 7`). The final model, used in all the analyses, is `sd5` (shift 5, the default).


<!-- REQUIRED INPUT FILES -->

<a id="required-input-files"></a>

## Required input files

The following files must be present in the data directory:

* **`cell_index.txt`**: ordered list of cell line names.
* **`genes_index.txt`**: table listing the genes with their identifiers: ENSEMBL, SYMBOL, and ENTREZID.
* **`CRISPR.txt`**: matrix of essentiality/viability values from DepMap 24Q4.
    * Rows: cell lines (ordered as in cell_index.txt).
    * Columns: genes (ordered as in genes_index.txt).
* **`Expression.txt`**: matrix of gene expression values from DepMap 24Q4. The workflow performs rank normalization and robust standardization internally. This file should therefore contain the expression values used as an input to that procedure rather than a pre-standardized matrix. 
    * Rows: cell lines (ordered as in cell_index.txt).
    * Columns: genes (ordered as in genes_index.txt).
* **`gMCSs.txt`**: binary matrix in which each row represents a gMCS and each column represents a gene; values indicate whether a gene belongs to the corresponding gMCS. Columns follow the gene order defined in genes_index.txt. 
* **`fold_x_data.txt`**: grouped 5-fold cross-validation assignments. Each file contains the `(cell_line, gene)` rows and their `Train`, `Validation` or `Test` group. Rows belonging to the same cell line must share the same split label. The `no_gene` rows represent the unperturbed wild-type profiles. 

The manuscript analyses 1,103 cancer cell lines, 386 metabolic genes and 2,983 biomass-related gMCSs of order up to four. 

The fold files are created by `code/R/K_fold_cross_validation.R`. The downstream analyses use these additional files in `data/`:

* **`cell_lines.xlsx`**: DepMap cell-line metadata, including the lineage of each cell line.
* **`SLKB_calculated_scores.csv`**: synthetic-lethality scores downloaded from SLKB.
* **`SLKB_data.csv`** and **`SLKB_data_full.csv`**: SLKB gene pairs and cell lines with the single- and double-knockout features used by the KAN notebook.
* **`tasks/`**: input data for the model with the gMCSs of all metabolic tasks, created by `code/R/prepare_tasks_data.R` from `gMCSs_tasks.txt`, `genes_index_tasks.txt` and the DepMap 24Q4 files in `DepMap_24Q4/`.


<p align="right">(<a href="#about-the-project">back to top</a>)</p>


<a id="expression-normalization"></a>

## Expression normalization

Expression preprocessing is implemented directly in `data_cv.py` and applied automatically during data loading, ensuring consistent preprocessing during both training and prediction:

1. Within each cell line, expression ranks are preserved while values are mapped to a common reference distribution based on gene-wise median expression. 
2. Each gene is then centered by its median across cell lines and scaled by its median absolute deviation (MAD), with 0.1 added to the denominator for numerical stability. 



<!-- TRAINING -->

<a id="training"></a>

## Training

To train one grouped cross-validation fold using the default configuration, run:

```bash
python code/python/train.py --fold 1 --seed 0
```

To train all five folds, run the command once for each fold: 

```bash
python code/python/train.py --fold 1 --seed 0
python code/python/train.py --fold 2 --seed 0
python code/python/train.py --fold 3 --seed 0
python code/python/train.py --fold 4 --seed 0
python code/python/train.py --fold 5 --seed 0
```

The fold number can also be supplied through `SLURM_ARRAY_TASK_ID` when running on a cluster. 


### Training outputs

For fold `X` and seed `S`, `train.py` writes: 

* `gMCS_Net_foldX_seedS.pt`: checkpoint containing the best model state, the complete model configuration, fold and seed information, and summary metrics. 
* `metrics_foldX.csv`: validation metrics and configuration information. Existing (configuration, seed) combinations recorded in this file are skipped automatically, allowing interrupted searches to resume. 


### Weights and Biases

Weights & Biases logging is optional. By default, runs are logged to the `gMCS-Net` project if `wandb` is installed and configured. Disable W&B without uninstalling it with: 

```bash
python code/python/train.py --fold 1 --seed 0 --wandb-project ""
```


<a id="prediction"></a>

## Prediction

To generate predictions for a trained fold: 

```bash
python code/python/predict.py --fold 1 --seed 0
```

By default, `predict.py` looks for: 

```text
results/cross-validation/gMCS_Net_fold1_seed0.pt
```

To use the final model provided in the repository, set the output folder to `sd5`:

```bash
python code/python/predict.py --fold 1 --seed 0 --output results/cross-validation/sd5
```

An explicit checkpoint can be provided with:

```bash
python code/python/predict.py --fold 1 --checkpoint path/to/model.pt
```

The model architecture is reconstructed from the configuration stored in the checkpoint, so architecture hyperparameters do not need to be passed again at prediction time.


### Prediction outputs

For each fold, two files are written:

* **`test_predictions_foldX_seedS.txt`**: raw knockout predictions.
* **`test_predictions_delta_foldX_seedS.txt`**: wild-type-corrected predictions, computed as the knockout prediction minus the corresponding unperturbed prediction for the same cell line.

The delta predictions are the outputs used for the quantitative analyses. `no_gene` rows have a delta value of zero by construction.

<a id="main-default-configuration"></a>


## Main default configuration

The defaults in `train.py` correspond to the configuration selected by validation loss and used for the main analyses:

| Parameter | Default | Description |
|---|---:|---|
| `--w-genes` | `2.31` | Initial gene-activation weight |
| `--w-gmcs` | `1.0` | Fixed gMCS-layer weight |
| `--T` | `8.0` | Temperature parameter for the smooth minimum used to aggregate gMCS activities |
| `--criterion` | `MSE` | Base loss function |
| `--mlp-hidden` | `8` | Hidden units in the transcriptional-context MLP |
| `--mlp-dropout` | `0.0` | MLP dropout |
| `--lam` | `5.0` | Weight of the gene-centered loss component |
| `--delta` | enabled | Train on wild-type-referenced predictions |
| `--lr` | `3e-3` | Adam learning rate |
| `--weight-decay` | `1e-3` | L2 weight decay applied only to the MLP parameters |
| `--epochs` | `800` | Maximum number of epochs |
| `--patience` | `50` | Early-stopping patience |
| `--steps-per-epoch` | `40` | Structured minibatch updates per epoch |
| `--genes-per-batch` | `64` | Genes sampled at each update |
| `--cells-per-batch` | `160` | Cell lines sampled at each update |
| `--schedule` | `constant` | Learning-rate schedule |
| `--chunk` | `32` | Genes evaluated per validation/prediction block |

At every training step, the script independently samples a block of genes and a block of training cell lines. It then evaluates the full perturbation grid for the selected genes and cell lines. This structured minibatch design provides multiple cell-line observations for each sampled gene, enabling computation of the gene-centered component of the objective.

<a id="hyperparameter-search"></a>


## Hyperparameter search

Run the predefined grid search for a fold with:

```bash
python code/python/train.py --fold 1 --seed 0 --grid
```

The grid varies the learning rate, MLP hidden width, MLP weight decay and dropout. Configurations are ranked by validation loss. Grid-search runs write their results to `metrics_foldX.csv` but do not save a checkpoint for every configuration.

To change the candidate values, edit `grid_configurations()` in `train.py`.

<p align="right">(<a href="#top">back to top</a>)</p>


<!-- DOWNSTREAM ANALYSES -->
<a id="downstream-analyses"></a>

# Downstream analyses in R

The scripts in `code/R/` read the input data from `data/` and the gMCS-Net predictions of the final model from `results/cross-validation/sd5/`. Run them with the `gMCS-Net` folder as the working directory.

| Script | Description |
|---|---|
| [`K_fold_cross_validation.R`](code/R/K_fold_cross_validation.R) | Creates the grouped 5-fold cross-validation split (`data/fold_1_data.txt` ... `fold_5_data.txt`). |
| [`AuxFunctions.R`](code/R/AuxFunctions.R), [`max_col_sparse.cpp`](code/R/max_col_sparse.cpp) | Fixed-threshold gMCS method and classification metrics, shared by the other scripts. |
| [`metrics.R`](code/R/metrics.R) | Compares gMCS-Net with the fixed-threshold method and XGBoost (classification metrics, correlations, ROC and precision-recall curves). Saves the XGBoost predictions in `results/XGBoost/`. |
| [`linear_models.R`](code/R/linear_models.R) | Lasso and ElasticNet models, one per gene. Saves their predictions in `results/linear_models/`. |
| [`general_vs_selective.R`](code/R/general_vs_selective.R) | Splits essentiality into general, lineage-dependent and within-lineage parts and evaluates how well each model predicts each part. |
| [`false_negatives.R`](code/R/false_negatives.R) | False negatives shared by gMCS-Net and XGBoost and KEGG enrichment of the genes involved. |
| [`graph_heatmap.R`](code/R/graph_heatmap.R) | Heatmaps of DepMap essentiality against the gMCS-Net and XGBoost predictions. |
| [`interpretability.R`](code/R/interpretability.R) | Classifies the genes according to the activation of the gene layer of the fold-2 model. |
| [`prepare_tasks_data.R`](code/R/prepare_tasks_data.R) | Builds `data/tasks/`, the input data with the gMCSs of all 57 metabolic tasks. |
| [`metrics_tasks.R`](code/R/metrics_tasks.R) | Evaluates the model trained with `train_tasks.py`. Requires `AuxFunctions.R` to be loaded first. |
| [`SLKB.R`](code/R/SLKB.R) | Filters SLKB to the genes and cell lines of the model and compares the predicted and observed synthetic-lethality scores. |
| [`Supp_gMCS_order.R`](code/R/Supp_gMCS_order.R) | Residuals of the predicted synthetic-lethality scores by the order of the smallest gMCS shared by each gene pair. |

`metrics.R` must be run before `general_vs_selective.R` and `false_negatives.R`, which read the XGBoost predictions it saves.

<p align="right">(<a href="#top">back to top</a>)</p>


<!-- GIMME AND IMAT -->
<a id="gimme-imat"></a>

# Context-specific metabolic models (GIMME and iMAT)

The folder `code/GIMME_iMAT/` compares gMCS-Net with the knockout predictions of context-specific metabolic models built with GIMME and iMAT for each cell line. The reference model is Human-GEM v1.4.0 in Ham's medium. The scripts are run in this order:

1. [`build_model.m`](code/GIMME_iMAT/build_model.m): builds the reference model (`model/human1_v140_ham.mat`) from Human-GEM v1.4.0 (`input/HumanGEM.mat`, available at https://github.com/SysBioChalmers/Human-GEM/tree/v1.4.0/model).
2. [`prep_expression.py`](code/GIMME_iMAT/prep_expression.py): prepares the DepMap expression of the Human-GEM genes in the cell lines of the study (`work/expr_human1.csv`).
3. [`run_context_models.m`](code/GIMME_iMAT/run_context_models.m): builds the GIMME or iMAT model of every cell line ([`gimme_one_line.m`](code/GIMME_iMAT/gimme_one_line.m), [`imat_one_line.m`](code/GIMME_iMAT/imat_one_line.m)) and simulates the knockout of each of the 386 genes. The growth ratios are saved in `results/`.
4. [`evaluate.py`](code/GIMME_iMAT/evaluate.py): compares gMCS-Net, GIMME and iMAT against DepMap.

[`setup_paths.m`](code/GIMME_iMAT/setup_paths.m) adds Gurobi and the COBRA Toolbox to the MATLAB path using the environment variables `GUROBI_MATLAB` and `COBRA_PATH`. `build_model.m` also needs `RAVEN_PATH`. For example:

```bash
cd code/GIMME_iMAT
matlab -batch "run('build_model.m')"
python prep_expression.py HumanGEM.xml OmicsExpressionProteinCodingGenesTPMLogp1.csv ../../data/cell_index.txt ../../data/genes_index.txt work
matlab -batch "METHOD='gimme'; run('run_context_models.m')"
matlab -batch "METHOD='imat'; run('run_context_models.m')"
python evaluate.py
```

The growth ratios and the evaluation used in the manuscript are provided in `code/GIMME_iMAT/results/` and `results/GIMME_iMAT/`.

<p align="right">(<a href="#top">back to top</a>)</p>


<!-- SLKB -->
<a id="slkb"></a>

# Synthetic Lethality Knowledge Base (SLKB)

The accompanying manuscript additionally evaluates whether information from gMCS-Net can generalize from single-gene perturbations to combinatorial genetic interactions. Double-gene perturbations are simulated with the trained gMCS-Net models and compared with synthetic-lethality evidence curated in the Synthetic Lethality Knowledge Base (SLKB).

gMCS-Net-predicted double-knockout essentiality is used as an additional feature in downstream interpretable MultKAN models together with the corresponding single-knockout essentiality values. Including the predicted double-knockout feature improves the recovery of experimentally supported synthetic-lethality signals, even though gMCS-Net itself is trained only on single-gene perturbations.

This SLKB analysis is downstream of the core `train.py` / `predict.py` cross-validation workflow described above, and is run in these steps:

1. [`code/R/SLKB.R`](code/R/SLKB.R) (section *Filter*): filters the SLKB scores (`data/SLKB_calculated_scores.csv`) to the 386 genes and to the cell lines that can be matched to DepMap (`data/SLKB_filtered.csv`).
2. [`code/python/doble_ko_SLKB.py`](code/python/doble_ko_SLKB.py): predicts the double knockout of every gene pair with the model of the fold whose test set contains the cell line, so the cell line was never seen during training:

    ```bash
    python code/python/doble_ko_SLKB.py --seed 0 --slkb data/SLKB_filtered.csv --checkpoint-dir results/cross-validation/sd5 --output results/SLKB/doble_ko_SLKB_predicciones.csv
    ```

3. [`code/R/SLKB.R`](code/R/SLKB.R) (sections *Load double KO predictions* to *SLKB predictions*): joins the double-knockout predictions with the predicted and experimental single-knockout essentiality of each gene of the pair. This is the table used by the KAN notebook (`data/SLKB_data.csv`).
4. [`code/python/SLKB_KAN_real_and_predSingles_OUTLIER_INCLUDED-with-gMCS-analysis.ipynb`](code/python/SLKB_KAN_real_and_predSingles_OUTLIER_INCLUDED-with-gMCS-analysis.ipynb): uses the single-knockout essentiality scores together with the gMCS-Net predicted double-knockout essentiality to train and evaluate the MultKAN models described in the manuscript. Its outputs are saved in `results/SLKB/`. Run it with the `gMCS-Net` folder as the working directory.
5. [`code/R/SLKB.R`](code/R/SLKB.R) (sections *SLKB results* to *Bootstrap*) and [`code/R/Supp_gMCS_order.R`](code/R/Supp_gMCS_order.R): compare the predicted and observed synthetic-lethality scores, using the KAN predictions in `results/SLKB/`.

<p align="right">(<a href="#top">back to top</a>)</p>


<!-- PAPER -->
<a id="paper"></a>

# Paper

**gMCS-Net: An interpretable fuzzy neural network to predict context-specific essential genes**

Laura Jareño, Luca Sára Pusztaházi, Naroa Barrena, Francisco J. Planes, Orsolya Csiszár, Angel Rubio.

This repository contains the model and training workflow described in the manuscript, including transcriptional-context correction, structured minibatches, wild-type-referenced training and prediction, the gene-centered loss term, and grouped 5-fold cross-validation by cell line.

<p align="right">(<a href="#top">back to top</a>)</p>


<!-- CONTRIBUTING -->
<a id="contributing"></a>

# Contributing

Contributions are welcome. If you have a suggestion or find an issue, please fork the repository and open a pull request, or create an issue in the GitHub repository.

1. Fork the project.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a pull request.


<!-- CONTACT -->
<a id="contact"></a>

# Contact

Laura Jareño - ljareno@unav.es


<!-- ACKNOWLEDGMENTS -->
<a id="acknowledgments"></a>

# Acknowledgments

* <a href="https://www.wandb.ai/">Weights & Biases</a>
* <a href="https://github.com/hyeon95y/SparseLinear">Sparse Linear</a>
* <a href="https://depmap.org/portal/">DepMap</a>
* <a href="https://github.com/lvalcarcel/gmctool">gmctool</a>
* <a href="https://slkb.osubmi.org/">Synthetic Lethality Knowledge Base (SLKB)</a>

<p align="right">(<a href="#top">back to top</a>)</p>

