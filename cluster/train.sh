#!/bin/bash

projectname="gMCS_Net_LELO_fold2_sd5" # name you want to give to your W&B project

modeldir="/scratch/ljareno/gMCS-Net/results/LELO/sd5/" # folder to store results

conda activate /scratch/ljareno/gMCS-Net/envs/gMCS-Net # conda environment path
wandb login "2cefa0ad5d309cc3a6ba4c4e8c80424b52f73ebe" # your W&B account (API key)

python -u "/scratch/ljareno/gMCS-Net/code/python/train_wandb.py" > $modeldir"gMCS_Net_LELO_fold2_sd5.log" 